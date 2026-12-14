"""GPU kernels for the plan's synapses: the connections as they are (510,609 of the brain's
7,410 x 7,410 possible pairs, 0.93 %), never as a dense matrix.

A hop sends every column's rates through the synapses. With rates laid kind by kind, XT
[sources, M] (M columns), and the connections in rows by receiving kind (CSR):

  forward       YT[t, :] = sum over t's connections (j, w) of w * XT[j, :]
  rates' grad   GXT[j, :] = sum over the connections out of j (t, w) of w * GYT[t, :]
                (the same kernel on the connections in rows by sending kind)
  strengths'    dW[e] = sum over columns of GYT[t_e, :] * XT[j_e, :] for every connection e
  grad

Rates are read in bf16 or fp32 and summed in fp32. With rates for 1,872 columns the whole of XT
(28 MB) stays in the card's L2 cache, so a connection costs one cached row read, not a 7,410-wide
dense row's arithmetic. The three are a custom op (ec::synapses) so torch.compile treats a hop's
synapses as one opaque step with its own backward.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _rows_kernel(rowptr, cols, vals, xt, yt, M, stride_x, stride_y, BLOCK_M: tl.constexpr, BLOCK_E: tl.constexpr):
    row = tl.program_id(0)
    mb = tl.program_id(1)
    offs_m = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    start = tl.load(rowptr + row)
    stop = tl.load(rowptr + row + 1)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for e0 in range(start, stop, BLOCK_E):
        offs_e = e0 + tl.arange(0, BLOCK_E)
        mask_e = offs_e < stop
        c = tl.load(cols + offs_e, mask=mask_e, other=0)
        w = tl.load(vals + offs_e, mask=mask_e, other=0.0)
        x = tl.load(xt + c[:, None].to(tl.int64) * stride_x + offs_m[None, :], mask=mask_e[:, None] & mask_m[None, :], other=0.0)
        acc += tl.sum(x.to(tl.float32) * w[:, None], axis=0)
    tl.store(yt + row.to(tl.int64) * stride_y + offs_m, acc.to(yt.dtype.element_ty), mask=mask_m)


@triton.jit
def _pairs_kernel(rows, cols, gyt, xt, out, E, M, stride_g, stride_x, BLOCK_E: tl.constexpr, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    offs_e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    mask_e = offs_e < E
    r = tl.load(rows + offs_e, mask=mask_e, other=0).to(tl.int64)
    c = tl.load(cols + offs_e, mask=mask_e, other=0).to(tl.int64)
    acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
    for m0 in range(0, M, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        mask = mask_e[:, None] & (offs_m < M)[None, :]
        g = tl.load(gyt + r[:, None] * stride_g + offs_m[None, :], mask=mask, other=0.0)
        x = tl.load(xt + c[:, None] * stride_x + offs_m[None, :], mask=mask, other=0.0)
        acc += tl.sum(g.to(tl.float32) * x.to(tl.float32), axis=1)
    tl.store(out + offs_e, acc, mask=mask_e)


def rows_product(rowptr, cols, vals, xt, n_rows, out_dtype):
    """CSR [n_rows x sources] times xt [sources, M] -> [n_rows, M]."""
    m = xt.shape[1]
    yt = torch.empty(n_rows, m, device=xt.device, dtype=out_dtype)
    block_m = 256
    grid = (n_rows, triton.cdiv(m, block_m))
    _rows_kernel[grid](rowptr, cols, vals, xt, yt, m, xt.stride(0), yt.stride(0), BLOCK_M=block_m, BLOCK_E=16, num_warps=2)
    return yt


def pair_dots(rows, cols, gyt, xt):
    """For every connection e: the dot over columns of gyt[rows[e]] and xt[cols[e]] -> [E] fp32."""
    e = rows.shape[0]
    out = torch.empty(e, device=xt.device, dtype=torch.float32)
    block_e = 128
    _pairs_kernel[(triton.cdiv(e, block_e),)](rows, cols, gyt, xt, out, e, xt.shape[1], gyt.stride(0), xt.stride(0), BLOCK_E=block_e, BLOCK_M=64, num_warps=8)
    return out


@torch.library.custom_op("ec::spread", mutates_args=())
def spread(xt: torch.Tensor, rowptr: torch.Tensor, cols: torch.Tensor, vals: torch.Tensor, n_out: int) -> torch.Tensor:
    """xt [sources, M] -> [n_out, M]: out[t] = sum over row t's entries (j, w) of w * xt[j].
    Kind-major layouts in and out: the transposes are left to the compiled code around the op,
    which folds them into the elementwise work that makes and uses the rates."""
    return rows_product(rowptr, cols, vals.float().contiguous(), xt.contiguous(), n_out, xt.dtype)


@spread.register_fake
def _(xt, rowptr, cols, vals, n_out):
    return xt.new_empty(n_out, xt.shape[1])


@torch.library.custom_op("ec::pair_grads", mutates_args=())
def pair_grads(gt: torch.Tensor, xt: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """gt [receivers, M], xt [sources, M] -> [E] fp32: for each connection (rows[e], cols[e]) the
    sum over columns of gt[rows[e]] * xt[cols[e]]."""
    return pair_dots(rows, cols, gt.contiguous(), xt.contiguous())


@pair_grads.register_fake
def _(gt, xt, rows, cols):
    return xt.new_empty(rows.shape[0], dtype=torch.float32)


class _Sparse(torch.autograd.Function):
    """The hop's synapses through the sparse kernels (custom ops, so torch.compile traces both
    directions as opaque steps)."""

    @staticmethod
    def forward(x, values, rowptr, cols, t_rowptr, t_cols, t_order, rows, n_out):
        xt = x.t().contiguous()
        return torch.ops.ec.spread(xt, rowptr, cols, values, n_out).t(), xt

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, values, rowptr, cols, t_rowptr, t_cols, t_order, rows, n_out = inputs
        ctx.save_for_backward(output[1], values, t_rowptr, t_cols, t_order, rows, cols)
        ctx.mark_non_differentiable(output[1])

    @staticmethod
    def backward(ctx, grad, _):
        xt, values, t_rowptr, t_cols, t_order, rows, cols = ctx.saved_tensors
        gt = grad.to(xt.dtype).t().contiguous()
        grad_x = grad_values = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.ops.ec.spread(gt, t_rowptr, t_cols, values.float()[t_order], xt.shape[0]).t()
        if ctx.needs_input_grad[1]:
            grad_values = torch.ops.ec.pair_grads(gt, xt, rows, cols).to(values.dtype)
        return grad_x, grad_values, None, None, None, None, None, None, None


def synapses(x, values, rowptr, cols, t_rowptr, t_cols, t_order, rows, n_out):
    """x [M, sources] -> [M, n_out] through the connections (CSR by receiving kind: rowptr, cols;
    by sending kind: t_rowptr, t_cols, with t_order the place of each in the first ordering;
    rows: each connection's receiving kind). The result is a kind-major view."""
    return _Sparse.apply(x, values, rowptr, cols, t_rowptr, t_cols, t_order, rows, n_out)[0]


def csr_of(index, n_rows, n_cols):
    """index [2, E] (rows, cols), sorted by row then col -> the structures `synapses` takes."""
    rows, cols = index[0], index[1]
    rowptr = torch.zeros(n_rows + 1, dtype=torch.int32, device=index.device)
    rowptr[1:] = torch.bincount(rows, minlength=n_rows).cumsum(0)
    order = torch.argsort(cols * n_rows + rows)
    t_cols = rows[order].to(torch.int32)
    t_rowptr = torch.zeros(n_cols + 1, dtype=torch.int32, device=index.device)
    t_rowptr[1:] = torch.bincount(cols, minlength=n_cols).cumsum(0)
    return rowptr, cols.to(torch.int32), t_rowptr, t_cols, order, rows.to(torch.int32)


# --- APL: the (k+1)-th strongest drive of each column, exactly, without sorting ---
#
# A drive's bits made into a key that orders as the values do (negative values' bits flipped,
# positive values' sign bit set), the k-th largest is found by counting passes over the row, a
# byte of the key at a time from the top: 256 bins of the byte among the values that agree with
# the bytes found so far, the bin the k-th falls in kept. Two passes for bf16, four for fp32:
# reads of a row instead of a sort, and the exact value topk would give.

@triton.jit
def _kth_kernel(x, out, k_ptr, N, stride, BITS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    k = tl.load(k_ptr)                                   # 1-based rank from the top
    bins = tl.arange(0, 256)
    prefix = 0                                           # the key's bytes found so far
    for p in tl.static_range(BITS // 8):
        shift = BITS - 8 * (p + 1)
        hist = tl.zeros((256,), dtype=tl.int32)
        for n0 in range(0, N, BLOCK):
            offs = n0 + tl.arange(0, BLOCK)
            m = offs < N
            v = tl.load(x + row * stride + offs, mask=m, other=0.0)
            if BITS == 16:
                b = v.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
                key = tl.where(b >= 0x8000, b ^ 0xFFFF, b | 0x8000).to(tl.uint32)
            else:
                b = v.to(tl.uint32, bitcast=True)
                key = tl.where(b >= 0x80000000, b ^ 0xFFFFFFFF, b | 0x80000000)
            if p == 0:
                inside = m
            else:
                inside = m & ((key >> (shift + 8)) == prefix)
            byte = tl.where(inside, (key >> shift) & 255, 0).to(tl.int32)
            hist += tl.histogram(byte, 256) - tl.where(bins == 0, tl.sum((~inside).to(tl.int32)), 0)
        above = tl.sum(tl.where(bins[None, :] > bins[:, None], hist[None, :], 0), axis=1)
        hit = (above < k) & (above + hist >= k)
        hb = tl.max(tl.where(hit, bins, -1))
        k = k - tl.sum(tl.where(bins > hb, hist, 0))
        prefix = (prefix << 8) | hb.to(tl.uint32)
    key = prefix.to(tl.uint32)
    if BITS == 16:
        b = tl.where(key >= 0x8000, key ^ 0x8000, key ^ 0xFFFF)
        val = (b & 0xFFFF).to(tl.int32).to(tl.int16).to(tl.bfloat16, bitcast=True)
    else:
        b = tl.where(key >= 0x80000000, key ^ 0x80000000, key ^ 0xFFFFFFFF)
        val = b.to(tl.float32, bitcast=True)
    tl.store(out + row, val)


def kth_largest(x, k):
    """x [R, N] (bf16 or fp32, rows contiguous), k a 1-element int tensor (1-based) -> [R] the
    k-th largest of each row, in x's dtype."""
    assert x.dtype in (torch.bfloat16, torch.float32) and x.stride(-1) == 1
    r = x.shape[0]
    out = torch.empty(r, device=x.device, dtype=x.dtype)
    bits = 16 if x.dtype == torch.bfloat16 else 32
    _kth_kernel[(r,)](x, out, k.to(torch.int32).reshape(1), x.shape[1], x.stride(0), BITS=bits, BLOCK=4096, num_warps=8)
    return out


@torch.library.custom_op("ec::apl_level", mutates_args=())
def apl_level(drive: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """drive [..., N] -> [..., 1]: the (k+1)-th largest of each row (k a 1-element tensor), the
    level APL quiets the Kenyon cells to."""
    flat = drive.reshape(-1, drive.shape[-1])
    if flat.dtype not in (torch.bfloat16, torch.float32):
        flat = flat.float()
    flat = flat.contiguous()
    return kth_largest(flat, k.reshape(1) + 1).to(drive.dtype).reshape(*drive.shape[:-1], 1)


@apl_level.register_fake
def _(drive, k):
    return drive.new_empty(*drive.shape[:-1], 1)


# Executed operations, for the cost accounting (ec/run.py measure_flops): a multiply and an add
# per connection per column for the synapses, and for APL one compare-and-count per drive per pass.
from torch.utils.flop_counter import register_flop_formula  # noqa: E402


@register_flop_formula(torch.ops.ec.spread)
def _spread_flops(xt_shape, rowptr_shape, cols_shape, vals_shape, n_out, *args, **kwargs):
    return 2 * cols_shape[0] * xt_shape[1]


@register_flop_formula(torch.ops.ec.pair_grads)
def _pair_flops(gt_shape, xt_shape, rows_shape, cols_shape, *args, **kwargs):
    return 2 * rows_shape[0] * xt_shape[1]


@register_flop_formula(torch.ops.ec.apl_level)
def _apl_flops(drive_shape, k_shape, *args, **kwargs):
    n = 1
    for d in drive_shape:
        n *= d
    return 2 * n
