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


@triton.jit
def _pairs_row_kernel(rowptr, cols, gyt, xt, out, M, stride_g, stride_x,
                      BLOCK_E: tl.constexpr, BLOCK_M: tl.constexpr):
    """Row-grouped pair dots: loads gyt[row, :] ONCE per row instead of once per edge (cuts memory traffic ~2x)."""
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(rowptr + row)
    stop = tl.load(rowptr + row + 1)
    for e0 in range(start, stop, BLOCK_E):
        offs_e = e0 + tl.arange(0, BLOCK_E)
        mask_e = offs_e < stop
        c = tl.load(cols + offs_e, mask=mask_e, other=0).to(tl.int64)
        acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
        for m0 in range(0, M, BLOCK_M):
            offs_m = m0 + tl.arange(0, BLOCK_M)
            mask_m = offs_m < M
            g = tl.load(gyt + row * stride_g + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            x = tl.load(xt + c[:, None] * stride_x + offs_m[None, :], mask=mask_e[:, None] & mask_m[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(x * g[None, :], axis=1)
        tl.store(out + offs_e, acc, mask=mask_e)


def rows_product(rowptr, cols, vals, xt, n_rows, out_dtype):
    """CSR [n_rows x sources] times xt [sources, M] -> [n_rows, M]."""
    m = xt.shape[1]
    yt = torch.empty(n_rows, m, device=xt.device, dtype=out_dtype)
    block_m = 256
    grid = (n_rows, triton.cdiv(m, block_m))
    _rows_kernel[grid](rowptr, cols, vals, xt, yt, m, xt.stride(0), yt.stride(0), BLOCK_M=block_m, BLOCK_E=16, num_warps=4)
    return yt


def pair_dots(rows, cols, gyt, xt):
    """For every connection e: the dot over columns of gyt[rows[e]] and xt[cols[e]] -> [E] fp32."""
    e = rows.shape[0]
    out = torch.empty(e, device=xt.device, dtype=torch.float32)
    block_e = 64
    _pairs_kernel[(triton.cdiv(e, block_e),)](rows, cols, gyt, xt, out, e, xt.shape[1], gyt.stride(0), xt.stride(0), BLOCK_E=block_e, BLOCK_M=128, num_warps=4)
    return out


# --- Fused single-pass Dale's-law excitatory/inhibitory conductances ---

@triton.jit
def _rows_ei_kernel(rowptr, cols, vals, xt, yet, yit, M, stride_x, stride_ye, stride_yi,
                    BLOCK_M: tl.constexpr, BLOCK_E: tl.constexpr):
    row = tl.program_id(0)
    mb = tl.program_id(1)
    offs_m = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    start = tl.load(rowptr + row)
    stop = tl.load(rowptr + row + 1)
    acc_e = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for e0 in range(start, stop, BLOCK_E):
        offs_e = e0 + tl.arange(0, BLOCK_E)
        mask_e = offs_e < stop
        c = tl.load(cols + offs_e, mask=mask_e, other=0)
        w = tl.load(vals + offs_e, mask=mask_e, other=0.0)
        x = tl.load(xt + c[:, None].to(tl.int64) * stride_x + offs_m[None, :],
                    mask=mask_e[:, None] & mask_m[None, :], other=0.0).to(tl.float32)
        acc_e += tl.sum(x * tl.maximum(w, 0.0)[:, None], axis=0)
        acc_i += tl.sum(x * tl.maximum(-w, 0.0)[:, None], axis=0)
    tl.store(yet + row.to(tl.int64) * stride_ye + offs_m, acc_e.to(yet.dtype.element_ty), mask=mask_m)
    tl.store(yit + row.to(tl.int64) * stride_yi + offs_m, acc_i.to(yit.dtype.element_ty), mask=mask_m)


@triton.jit
def _rows_ei_bwd_x_kernel(t_rowptr, t_cols, vals_t, get, git, gxt, M, stride_ge, stride_gi, stride_gx,
                          BLOCK_M: tl.constexpr, BLOCK_E: tl.constexpr):
    """Single-pass adjoint wrt x reading get/git directly without concatenating."""
    row = tl.program_id(0)
    mb = tl.program_id(1)
    offs_m = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    start = tl.load(t_rowptr + row)
    stop = tl.load(t_rowptr + row + 1)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for e0 in range(start, stop, BLOCK_E):
        offs_e = e0 + tl.arange(0, BLOCK_E)
        mask_e = offs_e < stop
        c = tl.load(t_cols + offs_e, mask=mask_e, other=0).to(tl.int64)
        w = tl.load(vals_t + offs_e, mask=mask_e, other=0.0)
        m_pos = mask_e & (w > 0.0)
        m_neg = mask_e & (w < 0.0)
        ge = tl.load(get + c[:, None] * stride_ge + offs_m[None, :], mask=m_pos[:, None] & mask_m[None, :], other=0.0).to(tl.float32)
        gi = tl.load(git + c[:, None] * stride_gi + offs_m[None, :], mask=m_neg[:, None] & mask_m[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(ge * tl.maximum(w, 0.0)[:, None] + gi * tl.maximum(-w, 0.0)[:, None], axis=0)
    tl.store(gxt + row.to(tl.int64) * stride_gx + offs_m, acc.to(gxt.dtype.element_ty), mask=mask_m)


@triton.jit
def _pairs_ei_row_kernel(rowptr, cols, vals, get, git, xt, out, M, stride_ge, stride_gi, stride_x,
                         BLOCK_E: tl.constexpr, BLOCK_M: tl.constexpr):
    """Row-grouped adjoint wrt signed values v: loads get[row] & git[row] ONCE per tile instead of per edge!"""
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(rowptr + row)
    stop = tl.load(rowptr + row + 1)
    for e0 in range(start, stop, BLOCK_E):
        offs_e = e0 + tl.arange(0, BLOCK_E)
        mask_e = offs_e < stop
        c = tl.load(cols + offs_e, mask=mask_e, other=0).to(tl.int64)
        v = tl.load(vals + offs_e, mask=mask_e, other=0.0)
        is_pos = v > 0.0
        is_neg = v < 0.0
        acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
        for m0 in range(0, M, BLOCK_M):
            offs_m = m0 + tl.arange(0, BLOCK_M)
            mask_m = offs_m < M
            ge = tl.load(get + row * stride_ge + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            gi = tl.load(git + row * stride_gi + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            x = tl.load(xt + c[:, None] * stride_x + offs_m[None, :], mask=mask_e[:, None] & mask_m[None, :], other=0.0).to(tl.float32)
            g = tl.where(is_pos[:, None], ge[None, :], tl.where(is_neg[:, None], -gi[None, :], 0.0))
            acc += tl.sum(x * g, axis=1)
        tl.store(out + offs_e, acc, mask=mask_e)


@torch.library.custom_op("ec::spread_ei", mutates_args=())
def spread_ei(xt: torch.Tensor, rowptr: torch.Tensor, cols: torch.Tensor, vals: torch.Tensor, n_out: int) -> tuple[torch.Tensor, torch.Tensor]:
    xt_c = xt.contiguous()
    vals_f = vals.float().contiguous()
    m = xt_c.shape[1]
    yet = torch.empty(n_out, m, device=xt_c.device, dtype=xt_c.dtype)
    yit = torch.empty(n_out, m, device=xt_c.device, dtype=xt_c.dtype)
    block_m = 256
    grid = (n_out, triton.cdiv(m, block_m))
    _rows_ei_kernel[grid](rowptr, cols, vals_f, xt_c, yet, yit, m, xt_c.stride(0), yet.stride(0), yit.stride(0),
                          BLOCK_M=block_m, BLOCK_E=16, num_warps=4)
    return yet, yit


@spread_ei.register_fake
def _(xt, rowptr, cols, vals, n_out):
    return xt.new_empty(n_out, xt.shape[1]), xt.new_empty(n_out, xt.shape[1])


@torch.library.custom_op("ec::spread_ei_bwd_x", mutates_args=())
def spread_ei_bwd_x(get: torch.Tensor, git: torch.Tensor, t_rowptr: torch.Tensor, t_cols: torch.Tensor, vals_t: torch.Tensor, n_src: int) -> torch.Tensor:
    get_c = get.contiguous()
    git_c = git.contiguous()
    vals_f = vals_t.float().contiguous()
    m = get_c.shape[1]
    gxt = torch.empty(n_src, m, device=get_c.device, dtype=get_c.dtype)
    block_m = 256
    grid = (n_src, triton.cdiv(m, block_m))
    _rows_ei_bwd_x_kernel[grid](t_rowptr, t_cols, vals_f, get_c, git_c, gxt, m, get_c.stride(0), git_c.stride(0), gxt.stride(0),
                                BLOCK_M=block_m, BLOCK_E=16, num_warps=4)
    return gxt


@spread_ei_bwd_x.register_fake
def _(get, git, t_rowptr, t_cols, vals_t, n_src):
    return get.new_empty(n_src, get.shape[1])


@torch.library.custom_op("ec::pair_grads_ei", mutates_args=())
def pair_grads_ei(get: torch.Tensor, git: torch.Tensor, xt: torch.Tensor, rowptr: torch.Tensor, cols: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
    get_c = get.contiguous()
    git_c = git.contiguous()
    xt_c = xt.contiguous()
    vals_f = vals.float().contiguous()
    e = cols.shape[0]
    n_out = rowptr.shape[0] - 1
    out = torch.empty(e, device=xt_c.device, dtype=torch.float32)
    _pairs_ei_row_kernel[(n_out,)](rowptr, cols, vals_f, get_c, git_c, xt_c, out, xt_c.shape[1],
                                   get_c.stride(0), git_c.stride(0), xt_c.stride(0), BLOCK_E=32, BLOCK_M=128, num_warps=4)
    return out


@pair_grads_ei.register_fake
def _(get, git, xt, rowptr, cols, vals):
    return xt.new_empty(cols.shape[0], dtype=torch.float32)


class _SparseEI(torch.autograd.Function):
    """Single-pass Dale's-law excitatory/inhibitory conductances: half the memory traffic and
    half the saved activation VRAM compared to calling `synapses` twice."""

    @staticmethod
    def forward(x, values, rowptr, cols, t_rowptr, t_cols, t_order, rows, n_out):
        xt = x.t().contiguous()
        yet, yit = torch.ops.ec.spread_ei(xt, rowptr, cols, values, n_out)
        return yet.t(), yit.t(), xt

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, values, rowptr, cols, t_rowptr, t_cols, t_order, rows, n_out = inputs
        ctx.save_for_backward(output[2], values, rowptr, cols, t_rowptr, t_cols, t_order)
        ctx.mark_non_differentiable(output[2])

    @staticmethod
    def backward(ctx, grad_e, grad_i, _):
        xt, values, rowptr, cols, t_rowptr, t_cols, t_order = ctx.saved_tensors
        get = grad_e.to(xt.dtype).t().contiguous()
        git = grad_i.to(xt.dtype).t().contiguous()
        grad_x = grad_values = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.ops.ec.spread_ei_bwd_x(get, git, t_rowptr, t_cols, values.float()[t_order], xt.shape[0]).t()
        if ctx.needs_input_grad[1]:
            grad_values = torch.ops.ec.pair_grads_ei(get, git, xt, rowptr, cols, values).to(values.dtype)
        return grad_x, grad_values, None, None, None, None, None, None, None


def synapses_ei(x, values, rowptr, cols, t_rowptr, t_cols, t_order, rows, n_out):
    """Single-pass conductances: returns (g_excite, g_quiet) with one transpose and one CSR pass."""
    ye, yi, _ = _SparseEI.apply(x, values, rowptr, cols, t_rowptr, t_cols, t_order, rows, n_out)
    return ye, yi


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


# --- Fused Sparse Mushroom Body: claw drive -> chunked APL k-WTA -> 5%-winner MBON ---
#
# Never materializes the dense [n_inputs, N_KC] claw matrix (41x waste at claws=6) and never saves
# the [M, N_KC] drive tensor for backward (20x VRAM savings at 5% winners), unlocking 16x-64x
# superhuman KC dendrite densities inside 12 GB VRAM.

@triton.jit
def _kc_claw_drive_kernel(x, claw_inp, claw_w, kc_bias, drive, M, N_HELD, stride_xm, stride_dm,
                          CLAWS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_KC: tl.constexpr):
    mb = tl.program_id(0)
    kb = tl.program_id(1)
    offs_m = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_kc = kb * BLOCK_KC + tl.arange(0, BLOCK_KC)
    mask_m = offs_m < M
    mask_kc = offs_kc < N_HELD
    acc = tl.load(kc_bias + offs_kc, mask=mask_kc, other=0.0).to(tl.float32)[None, :] + tl.zeros((BLOCK_M, BLOCK_KC), dtype=tl.float32)
    for j in tl.static_range(CLAWS):
        inp = tl.load(claw_inp + offs_kc.to(tl.int64) * CLAWS + j, mask=mask_kc, other=0).to(tl.int64)
        w = tl.load(claw_w + offs_kc.to(tl.int64) * CLAWS + j, mask=mask_kc, other=0.0).to(tl.float32)
        xv = tl.load(x + offs_m[:, None].to(tl.int64) * stride_xm + inp[None, :],
                     mask=mask_m[:, None] & mask_kc[None, :], other=0.0).to(tl.float32)
        acc += xv * w[None, :]
    tl.store(drive + offs_m[:, None].to(tl.int64) * stride_dm + offs_kc[None, :],
             acc.to(drive.dtype.element_ty), mask=mask_m[:, None] & mask_kc[None, :])


@triton.jit
def _extract_winners_kernel(drive, level, win_idx, win_val, N_HELD, K, stride_dm, stride_wi, stride_wv,
                            BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    lev = tl.load(level + row).to(tl.float32)
    cnt = tl.zeros((), dtype=tl.int32)
    for n0 in range(0, N_HELD, BLOCK):
        offs = n0 + tl.arange(0, BLOCK)
        m = offs < N_HELD
        v = tl.load(drive + row * stride_dm + offs, mask=m, other=-1.0e30).to(tl.float32)
        active = m & (v > lev)
        cs = tl.cumsum(active.to(tl.int32), axis=0)
        pos = cnt + cs - 1
        store_m = active & (pos < K)
        tl.store(win_idx + row * stride_wi + pos, offs.to(tl.int32), mask=store_m)
        tl.store(win_val + row * stride_wv + pos, (v - lev).to(win_val.dtype.element_ty), mask=store_m)
        cnt += tl.sum(active.to(tl.int32), axis=0)


@triton.jit
def _sparse_mbon_fwd_kernel(win_idx, win_val, kc_to_mbon, comp, M, K, D,
                            stride_wi, stride_wv, stride_wm, stride_cm,
                            BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    db = tl.program_id(1)
    offs_d = db * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        val = tl.load(win_val + row * stride_wv + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        idx = tl.load(win_idx + row * stride_wi + offs_k, mask=mask_k, other=0).to(tl.int64)
        w = tl.load(kc_to_mbon + idx[:, None] * stride_wm + offs_d[None, :],
                    mask=mask_k[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(w * val[:, None], axis=0)
    tl.store(comp + row * stride_cm + offs_d, acc.to(comp.dtype.element_ty), mask=mask_d)


@triton.jit
def _sparse_mbon_bwd_val_kernel(win_idx, win_val, kc_to_mbon, grad_comp, grad_win_val, M, K, D,
                                stride_wi, stride_wv, stride_wm, stride_gc, stride_gwv,
                                BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    kb = tl.program_id(1)
    offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    val = tl.load(win_val + row * stride_wv + offs_k, mask=mask_k, other=0.0).to(tl.float32)
    active = mask_k & (val > 0.0)
    idx = tl.load(win_idx + row * stride_wi + offs_k, mask=active, other=0).to(tl.int64)
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for d0 in range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        gc = tl.load(grad_comp + row * stride_gc + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        w = tl.load(kc_to_mbon + idx[:, None] * stride_wm + offs_d[None, :],
                    mask=active[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(w * gc[None, :], axis=1)
    tl.store(grad_win_val + row * stride_gwv + offs_k, tl.where(active, acc, 0.0), mask=mask_k)


@triton.jit
def _sparse_mbon_bwd_w_kernel(win_idx, win_val, grad_comp, grad_w, M, K, D,
                              stride_wi, stride_wv, stride_gc, stride_gw,
                              BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    kb = tl.program_id(1)
    db = tl.program_id(2)
    offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_d = db * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_k = offs_k < K
    mask_d = offs_d < D
    val = tl.load(win_val + row * stride_wv + offs_k, mask=mask_k, other=0.0).to(tl.float32)
    active = mask_k & (val > 0.0)
    idx = tl.load(win_idx + row * stride_wi + offs_k, mask=active, other=0).to(tl.int64)
    gc = tl.load(grad_comp + row * stride_gc + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    upd = val[:, None] * gc[None, :]
    tl.atomic_add(grad_w + idx[:, None] * stride_gw + offs_d[None, :], upd, mask=active[:, None] & mask_d[None, :])


@triton.jit
def _sparse_claw_bwd_kernel(x, claw_inp, claw_w, win_idx, win_val, grad_win_val,
                            grad_x, grad_claw_w, grad_bias, M, K, stride_xm, stride_wi, stride_wv, stride_gwv,
                            CLAWS: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    kb = tl.program_id(1)
    offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    val = tl.load(win_val + row * stride_wv + offs_k, mask=mask_k, other=0.0).to(tl.float32)
    active = mask_k & (val > 0.0)
    idx = tl.load(win_idx + row * stride_wi + offs_k, mask=active, other=0).to(tl.int64)
    gv = tl.load(grad_win_val + row * stride_gwv + offs_k, mask=active, other=0.0).to(tl.float32)
    tl.atomic_add(grad_bias + idx, gv, mask=active)
    for j in tl.static_range(CLAWS):
        inp = tl.load(claw_inp + idx * CLAWS + j, mask=active, other=0).to(tl.int64)
        w = tl.load(claw_w + idx * CLAWS + j, mask=active, other=0.0).to(tl.float32)
        xv = tl.load(x + row * stride_xm + inp, mask=active, other=0.0).to(tl.float32)
        tl.atomic_add(grad_claw_w + idx * CLAWS + j, gv * xv, mask=active)
        tl.atomic_add(grad_x + row * stride_xm + inp, gv * w, mask=active)


def kc_claw_drive(x, claw_inp, claw_w, kc_bias, n_held, out_dtype):
    """Compute sparse KC drive [M, n_held] directly from claws without dense [n_in, N_KC] matrix."""
    x_c = x.contiguous()
    m = x_c.shape[0]
    claws = claw_inp.shape[1]
    drive = torch.empty(m, n_held, device=x_c.device, dtype=out_dtype)
    block_m, block_kc = 32, 128
    grid = (triton.cdiv(m, block_m), triton.cdiv(n_held, block_kc))
    _kc_claw_drive_kernel[grid](
        x_c, claw_inp, claw_w.float().contiguous(), kc_bias.float().contiguous(), drive,
        m, n_held, x_c.stride(0), drive.stride(0),
        CLAWS=claws, BLOCK_M=block_m, BLOCK_KC=block_kc, num_warps=4,
    )
    return drive


@torch.library.custom_op("ec::mb_sparse_fwd", mutates_args=())
def mb_sparse_fwd(x: torch.Tensor, claw_inp: torch.Tensor, claw_w: torch.Tensor, kc_bias: torch.Tensor,
                  kc_to_mbon: torch.Tensor, n_held: int, k: int, loosen: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked sparse KC drive -> exact APL k-WTA -> 5%-winner sparse MBON projection.
    Returns (comp [M, D], win_idx [M, k], win_val [M, k])."""
    x_c = x.contiguous()
    cw = claw_w.float().contiguous()
    kb = kc_bias.float().contiguous()
    w_mbon = kc_to_mbon.contiguous()
    m = x_c.shape[0]
    d = w_mbon.shape[1]
    drive_dtype = x_c.dtype if x_c.dtype in (torch.bfloat16, torch.float32) else torch.float32
    win_idx = torch.zeros(m, k, device=x_c.device, dtype=torch.int32)
    win_val = torch.zeros(m, k, device=x_c.device, dtype=drive_dtype)
    k_t = torch.tensor([k + 1], device=x_c.device, dtype=torch.int32)
    # Chunk along M so transient drive buffer stays <= ~130 MB even at 64x (260k KCs)!
    chunk = max(1, min(m, (64 * 1024 * 1024) // max(1, n_held)))
    for m0 in range(0, m, chunk):
        m1 = min(m, m0 + chunk)
        dr = kc_claw_drive(x_c[m0:m1], claw_inp, cw, kb, n_held, drive_dtype)
        if loosen > 0.0:
            u = torch.rand(dr.shape, device=dr.device).clamp_(1e-6, 1.0 - 1e-6)
            spread = dr.float().std(-1, keepdim=True).to(dr.dtype)
            dr = dr + (loosen * spread) * (-torch.log(-torch.log(u))).to(dr.dtype)
        lev = kth_largest(dr, k_t)
        wi_c = win_idx[m0:m1]
        wv_c = win_val[m0:m1]
        _extract_winners_kernel[(m1 - m0,)](
            dr, lev, wi_c, wv_c, n_held, k, dr.stride(0), wi_c.stride(0), wv_c.stride(0),
            BLOCK=2048, num_warps=8,
        )
    comp = torch.empty(m, d, device=x_c.device, dtype=x_c.dtype)
    block_d = min(128, triton.next_power_of_2(d))
    _sparse_mbon_fwd_kernel[(m, triton.cdiv(d, block_d))](
        win_idx, win_val, w_mbon, comp, m, k, d,
        win_idx.stride(0), win_val.stride(0), w_mbon.stride(0), comp.stride(0),
        BLOCK_K=32, BLOCK_D=block_d, num_warps=4,
    )
    return comp, win_idx, win_val


@mb_sparse_fwd.register_fake
def _(x, claw_inp, claw_w, kc_bias, kc_to_mbon, n_held, k, loosen):
    m = x.shape[0]
    d = kc_to_mbon.shape[1]
    dt = x.dtype if x.dtype in (torch.bfloat16, torch.float32) else torch.float32
    return x.new_empty(m, d), x.new_empty(m, k, dtype=torch.int32), x.new_empty(m, k, dtype=dt)


@torch.library.custom_op("ec::mb_sparse_bwd", mutates_args=())
def mb_sparse_bwd(grad_comp: torch.Tensor, x: torch.Tensor, claw_inp: torch.Tensor, claw_w: torch.Tensor,
                  kc_to_mbon: torch.Tensor, win_idx: torch.Tensor, win_val: torch.Tensor,
                  need_x: bool, need_cw: bool, need_b: bool, need_mbon: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gc = grad_comp.contiguous()
    x_c = x.contiguous()
    cw = claw_w.float().contiguous()
    w_mbon = kc_to_mbon.contiguous()
    m, k = win_idx.shape
    n_kc, d = w_mbon.shape
    claws = claw_inp.shape[1]
    block_d = min(128, triton.next_power_of_2(d))

    grad_w = torch.zeros(n_kc, d, device=x_c.device, dtype=torch.float32)
    if need_mbon:
        _sparse_mbon_bwd_w_kernel[(m, triton.cdiv(k, 32), triton.cdiv(d, block_d))](
            win_idx, win_val, gc, grad_w, m, k, d,
            win_idx.stride(0), win_val.stride(0), gc.stride(0), grad_w.stride(0),
            BLOCK_K=32, BLOCK_D=block_d, num_warps=4,
        )

    grad_x = torch.zeros(x_c.shape, device=x_c.device, dtype=torch.float32)
    grad_cw = torch.zeros(n_kc, claws, device=x_c.device, dtype=torch.float32)
    grad_b = torch.zeros(n_kc, device=x_c.device, dtype=torch.float32)
    if need_x or need_cw or need_b:
        gwv = torch.empty(m, k, device=x_c.device, dtype=torch.float32)
        _sparse_mbon_bwd_val_kernel[(m, triton.cdiv(k, 32))](
            win_idx, win_val, w_mbon, gc, gwv, m, k, d,
            win_idx.stride(0), win_val.stride(0), w_mbon.stride(0), gc.stride(0), gwv.stride(0),
            BLOCK_K=32, BLOCK_D=block_d, num_warps=4,
        )
        _sparse_claw_bwd_kernel[(m, triton.cdiv(k, 64))](
            x_c, claw_inp, cw, win_idx, win_val, gwv, grad_x, grad_cw, grad_b,
            m, k, x_c.stride(0), win_idx.stride(0), win_val.stride(0), gwv.stride(0),
            CLAWS=claws, BLOCK_K=64, num_warps=4,
        )
    return grad_x.to(x_c.dtype), grad_cw.to(claw_w.dtype), grad_b, grad_w.to(kc_to_mbon.dtype)


@mb_sparse_bwd.register_fake
def _(grad_comp, x, claw_inp, claw_w, kc_to_mbon, win_idx, win_val, need_x, need_cw, need_b, need_mbon):
    return (
        x.new_empty(x.shape),
        claw_w.new_empty(claw_w.shape),
        x.new_empty(kc_to_mbon.shape[0], dtype=torch.float32),
        kc_to_mbon.new_empty(kc_to_mbon.shape),
    )


class _SparseMushroomBody(torch.autograd.Function):
    @staticmethod
    def forward(x, claw_inp, claw_w, kc_bias, kc_to_mbon, n_held, k, loosen):
        comp, win_idx, win_val = torch.ops.ec.mb_sparse_fwd(x, claw_inp, claw_w, kc_bias, kc_to_mbon, n_held, k, loosen)
        return comp, win_idx, win_val

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, claw_inp, claw_w, kc_bias, kc_to_mbon, n_held, k, loosen = inputs
        _, win_idx, win_val = output
        ctx.save_for_backward(x, claw_inp, claw_w, kc_to_mbon, win_idx, win_val)
        ctx.mark_non_differentiable(win_idx, win_val)

    @staticmethod
    def backward(ctx, grad_comp, _gi, _gv):
        x, claw_inp, claw_w, kc_to_mbon, win_idx, win_val = ctx.saved_tensors
        gx, gcw, gb, gw = torch.ops.ec.mb_sparse_bwd(
            grad_comp, x, claw_inp, claw_w, kc_to_mbon, win_idx, win_val,
            ctx.needs_input_grad[0], ctx.needs_input_grad[2], ctx.needs_input_grad[3], ctx.needs_input_grad[4],
        )
        return (
            gx if ctx.needs_input_grad[0] else None,
            None,
            gcw if ctx.needs_input_grad[2] else None,
            gb if ctx.needs_input_grad[3] else None,
            gw if ctx.needs_input_grad[4] else None,
            None, None, None,
        )


def sparse_mushroom_body(x, claw_inp, claw_w, kc_bias, kc_to_mbon, n_held, k, loosen=0.0):
    """Fused sparse claw drive -> exact APL k-WTA -> 5%-winner MBON projection [M, D]."""
    comp, _, _ = _SparseMushroomBody.apply(x, claw_inp, claw_w, kc_bias, kc_to_mbon, int(n_held), int(k), float(loosen))
    return comp


# Executed operations, for the cost accounting (ec/run.py measure_flops): a multiply and an add
# per connection per column for the synapses, and for APL one compare-and-count per drive per pass.
from torch.utils.flop_counter import register_flop_formula  # noqa: E402


@register_flop_formula(torch.ops.ec.spread)
def _spread_flops(xt_shape, rowptr_shape, cols_shape, vals_shape, n_out, *args, **kwargs):
    return 2 * cols_shape[0] * xt_shape[1]


@register_flop_formula(torch.ops.ec.spread_ei)
def _spread_ei_flops(xt_shape, rowptr_shape, cols_shape, vals_shape, n_out, *args, **kwargs):
    return 2 * cols_shape[0] * xt_shape[1]


@register_flop_formula(torch.ops.ec.spread_ei_bwd_x)
def _spread_ei_bwd_flops(get_shape, git_shape, t_rowptr_shape, t_cols_shape, vals_t_shape, n_src, *args, **kwargs):
    return 2 * t_cols_shape[0] * get_shape[1]


@register_flop_formula(torch.ops.ec.pair_grads)
def _pair_flops(gt_shape, xt_shape, rows_shape, cols_shape, *args, **kwargs):
    return 2 * rows_shape[0] * xt_shape[1]


@register_flop_formula(torch.ops.ec.pair_grads_ei)
def _pair_ei_flops(get_shape, git_shape, xt_shape, rowptr_shape, cols_shape, vals_shape, *args, **kwargs):
    return 2 * cols_shape[0] * xt_shape[1]


@register_flop_formula(torch.ops.ec.apl_level)
def _apl_flops(drive_shape, k_shape, *args, **kwargs):
    n = 1
    for d in drive_shape:
        n *= d
    return 2 * n


@register_flop_formula(torch.ops.ec.mb_sparse_fwd)
def _mb_sparse_fwd_flops(x_shape, claw_inp_shape, claw_w_shape, kc_bias_shape, kc_to_mbon_shape, n_held, k, loosen, *args, **kwargs):
    m = x_shape[0]
    claws = claw_inp_shape[1]
    d = kc_to_mbon_shape[1]
    return m * (2 * n_held * claws + 2 * n_held + 2 * k * d)


@register_flop_formula(torch.ops.ec.mb_sparse_bwd)
def _mb_sparse_bwd_flops(gc_shape, x_shape, claw_inp_shape, claw_w_shape, kc_to_mbon_shape, wi_shape, wv_shape, *args, **kwargs):
    m, k = wi_shape[0], wi_shape[1]
    claws = claw_inp_shape[1]
    d = kc_to_mbon_shape[1]
    return m * (4 * k * d + 4 * k * claws)
