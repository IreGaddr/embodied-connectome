"""Where the kinds' synapses are, and the field each kind's currents raise at every other's.

A nerve cell's membrane current leaves it through its membrane, most of it where its synapses
are, and spreads through the tissue around, which conducts (sigma = 0.3 S/m, the brain's grey
matter). A current I from a point raises the potential I / (4 pi sigma r) at distance r. A kind
of cell is a population with its synapse sites spread through the neuropils; the field kernel
between two kinds is the mean of that potential over every pair of their sites:

    K[i, j] = mean over sites a of i, b of j of 1 / (4 pi sigma |a - b|)        (ohms)

so that a kind's membrane current I_j raises the mean potential K[i, j] I_j over kind i's sites.

The sites are FlyEM's: every synapse of the male fly's central nervous system with its position
(syn-points-male-cns-v1.0-minconf-0.5.feather, 357 million pre- and postsynaptic points, CC BY;
fetched beside the other FlyEM tables in LostVale's external/connectome/male-cns-v1.0), each
point's body matched to its cell type by the body annotations.

Building it (`python -m ec.geometry build`):
  1. the sites are binned, kind by kind, into cubes of VOXEL micrometres (streamed a batch at a
     time: the table is 13 GB);
  2. for each part (eye, brain, body), each kind's share of its sites in each cube, D [kinds,
     cubes], is convolved with the kernel on the cube grid by FFT (the kernel at the cube's own
     centre is its mean over a cube) and K = D (G * D)^T;
  3. K is symmetric and positive; its leading eigenmodes are kept (K = U diag(lambda) U^T) with
     the share of K's Frobenius norm they hold, scaled so the largest lambda is 1 (the coupling
     each kind has to the field is learnt: ec/biophysics.py), the ohms kept beside.

The result is data/plan/geometry.npz.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "plan" / "geometry.npz"
FLYEM = Path.home() / "code" / "games" / "lostvale" / "external" / "connectome" / "male-cns-v1.0"
VOXEL_NM = 8.0                       # FlyEM's voxel
VOXEL = 8.0                          # micrometres to a cube of the grid
SIGMA_TISSUE = 0.3                   # S/m
MODES = 256


def _type_of_body():
    import pyarrow.feather as feather
    from .plan import Plan
    plan = Plan(ROOT / "data/plan/plan.rvmp", ROOT / "data/plan/fly_connectome.rvcn")
    index = {k.name: i for i, k in enumerate(plan.names)}
    ann = feather.read_table(FLYEM / "body-annotations-male-cns-v1.0-minconf-0.5.feather", columns=["bodyId", "type"]).to_pandas()
    ann = ann[ann.type.notna()]
    kind = ann.type.map(index)
    ann = ann[kind.notna()]
    return plan, ann.bodyId.to_numpy(np.int64), kind[kind.notna()].to_numpy(np.int64)


def bin_sites(log=print):
    """-> (kinds, cubes, counts) of every (kind, cube) with sites, the grid's origin and shape."""
    import pyarrow as pa
    import pyarrow.ipc as ipc
    plan, bodies, kinds = _type_of_body()
    order = np.argsort(bodies)
    bodies, kinds = bodies[order], kinds[order]
    table = ipc.open_file(pa.memory_map(str(FLYEM / "syn-points-male-cns-v1.0-minconf-0.5.feather")))
    step = VOXEL * 1000.0 / VOXEL_NM                     # FlyEM voxels to a cube
    # First pass: the extent (the columns x, y, z alone).
    lo = np.full(3, np.iinfo(np.int64).max)
    hi = np.full(3, np.iinfo(np.int64).min)
    for i in range(table.num_record_batches):
        b = table.get_batch(i)
        for d, c in enumerate(("x", "y", "z")):
            col = b.column(c).to_numpy()
            lo[d] = min(lo[d], int(col.min()))
            hi[d] = max(hi[d], int(col.max()))
    shape = ((hi - lo) // step).astype(np.int64) + 1
    log(f"extent {lo} .. {hi} (FlyEM voxels): a grid of {tuple(shape)} cubes of {VOXEL} um")
    parts_k, parts_c, parts_n = [], [], []
    pending_k, pending_c = [], []
    pending = 0
    total = 0
    began = time.time()

    def reduce(ks, cs):
        key = ks * int(np.prod(shape)) + cs
        u, n = np.unique(key, return_counts=True)
        return u // int(np.prod(shape)), u % int(np.prod(shape)), n

    for i in range(table.num_record_batches):
        b = table.get_batch(i)
        body = b.column("body").to_numpy()
        at = np.searchsorted(bodies, body)
        at = np.minimum(at, len(bodies) - 1)
        typed = bodies[at] == body
        if not typed.any():
            continue
        k = kinds[at[typed]]
        cube = np.zeros(int(typed.sum()), np.int64)
        for d, c in enumerate(("x", "y", "z")):
            coord = (b.column(c).to_numpy()[typed].astype(np.int64) - lo[d]) // int(step)
            cube = cube * shape[d] + coord
        pending_k.append(k)
        pending_c.append(cube)
        pending += len(k)
        total += len(k)
        if pending > 20_000_000 or i == table.num_record_batches - 1:
            k3, c3, n3 = reduce(np.concatenate(pending_k), np.concatenate(pending_c))
            parts_k.append(k3)
            parts_c.append(c3)
            parts_n.append(n3)
            pending_k, pending_c, pending = [], [], 0
            log(f"  batch {i + 1}/{table.num_record_batches}: {total / 1e6:.0f} M typed sites, {time.time() - began:.0f} s")
    ks, cs, ns = np.concatenate(parts_k), np.concatenate(parts_c), np.concatenate(parts_n)
    key = ks * int(np.prod(shape)) + cs
    order = np.argsort(key, kind="stable")
    key, ns = key[order], ns[order]
    u, first = np.unique(key, return_index=True)
    counts = np.add.reduceat(ns, first)
    return plan, u // int(np.prod(shape)), u % int(np.prod(shape)), counts, lo, shape


def _cube_self_mean():
    """The mean over a unit cube of 1 / r from its centre (by midpoint quadrature)."""
    n = 64
    g = (np.arange(n) + 0.5) / n - 0.5
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    return float(np.mean(1.0 / np.sqrt(x * x + y * y + z * z)))


def field_of_part(members, kinds, cubes, counts, shape, log=print, device="cuda"):
    """K [n, n] (ohms) for the kinds `members` (global kind numbers, in the part's order)."""
    import torch
    n = len(members)
    place = np.full(int(kinds.max()) + 1, -1, np.int64)
    place[members] = np.arange(n)
    keep = place[kinds] >= 0
    rows, cols, vals = place[kinds[keep]], cubes[keep], counts[keep].astype(np.float64)
    sums = np.bincount(rows, weights=vals, minlength=n)
    missing = int((sums == 0).sum())
    if missing:
        # (kinds FlyEM has no typed sites for: their current raises no field and none reaches them)
        log(f"  {missing} kinds without synapse sites: no field coupling")
    vals = vals / sums[rows]
    order = np.argsort(rows, kind="stable")
    rows, cols, vals = rows[order], cols[order], vals[order]
    starts = np.searchsorted(rows, np.arange(n + 1))
    # The part's own box of cubes.
    zyx = np.stack(np.unravel_index(cols, tuple(int(x) for x in shape)), 1)
    lo, hi = zyx.min(0), zyx.max(0)
    box = hi - lo + 1
    local = np.ravel_multi_index(tuple((zyx - lo).T), tuple(box))
    log(f"  {n} kinds over a box of {tuple(box)} cubes, {len(vals)} (kind, cube) entries")
    dev = torch.device(device)
    # The kernel on the doubled grid (linear, not circular, convolution), in ohms.
    size = tuple(int(2 * b) for b in box)
    axes = [torch.fft.fftfreq(s, d=1.0 / s, device=dev).double() for s in size]      # whole-cube offsets, wrapped
    a = VOXEL * 1e-6
    gz, gy, gx = torch.meshgrid(*axes, indexing="ij")
    r = torch.sqrt(gz * gz + gy * gy + gx * gx) * a
    green = 1.0 / (4.0 * np.pi * SIGMA_TISSUE * r.clamp_min(1e-30))
    green[0, 0, 0] = _cube_self_mean() / (4.0 * np.pi * SIGMA_TISSUE * a)
    green_f = torch.fft.rfftn(green.float(), s=size)
    del green, r, gz, gy, gx
    d = torch.sparse_coo_tensor(torch.tensor(np.stack([rows, local])), torch.tensor(vals, dtype=torch.float32), (n, int(np.prod(box)))).coalesce().to(dev).to_sparse_csr()
    rows_d = torch.tensor(rows, device=dev)
    local_d = torch.tensor(local, device=dev)
    vals_d = torch.tensor(vals, dtype=torch.float32, device=dev)
    k = torch.zeros(n, n, dtype=torch.float64, device=dev)
    chunk = 8
    began = time.time()
    for j0 in range(0, n, chunk):
        j1 = min(n, j0 + chunk)
        block = torch.zeros(j1 - j0, *[int(b) for b in box], device=dev)
        a0, a1 = int(starts[j0]), int(starts[j1])
        block.view(j1 - j0, -1).index_put_((rows_d[a0:a1] - j0, local_d[a0:a1]), vals_d[a0:a1], accumulate=True)
        if j0 % (chunk * 100) == 0:
            log(f"    kinds {j0}/{n}, {time.time() - began:.0f} s")
        phi = torch.fft.irfftn(torch.fft.rfftn(block, s=size) * green_f, s=size)[:, :box[0], :box[1], :box[2]]
        k[:, j0:j1] = (d @ phi.reshape(j1 - j0, -1).t().contiguous()).double()
    k = 0.5 * (k + k.t())
    return k.cpu().numpy()


def modes_of(k, modes=MODES):
    """The leading eigenmodes of a symmetric kernel: U [n, r], lambda [r] (largest 1), the ohms
    of that 1, and the share of the kernel's Frobenius norm held."""
    import torch
    w, v = torch.linalg.eigh(torch.tensor(k, dtype=torch.float64, device="cuda"))
    order = torch.argsort(w.abs(), descending=True)[:modes]
    w, v = w[order], v[:, order]
    held = float(torch.sqrt((w * w).sum() / (torch.tensor(k, dtype=torch.float64, device="cuda") ** 2).sum()))
    scale = float(w.abs().max())
    return v.float().cpu().numpy(), (w / scale).float().cpu().numpy(), scale, held


def build():
    from .plan import EYE, BRAIN, BODY, PART_NAMES
    log = lambda m: print(m, flush=True)
    plan, kinds, cubes, counts, lo, shape = bin_sites(log)
    out = {"voxel_um": VOXEL, "sigma_tissue": SIGMA_TISSUE, "origin": lo, "shape": shape}
    for part in (EYE, BRAIN, BODY):
        log(f"the {PART_NAMES[part]}'s field")
        k = field_of_part(plan.of_part[part], kinds, cubes, counts, shape, log)
        u, lam, ohms, held = modes_of(k)
        log(f"  K: {ohms:.3e} ohms at its largest mode; {len(lam)} modes hold {100 * held:.2f} % of it")
        out[f"{PART_NAMES[part]}_u"] = u
        out[f"{PART_NAMES[part]}_lam"] = lam
        out[f"{PART_NAMES[part]}_ohms"] = ohms
        out[f"{PART_NAMES[part]}_held"] = held
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **out)
    log(f"wrote {OUT}")


def part_field(part_name, modes=MODES):
    """(U, lambda) of a part's field kernel, its leading `modes` modes; None if not built."""
    if not OUT.exists():
        raise FileNotFoundError(f"{OUT} is missing: build it with `python -m ec.geometry build`")
    g = np.load(OUT)
    return g[f"{part_name}_u"][:, :modes], g[f"{part_name}_lam"][:modes]


def brain_field(modes=MODES):
    return part_field("brain", modes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build"])
    a = ap.parse_args()
    sys.exit(build())
