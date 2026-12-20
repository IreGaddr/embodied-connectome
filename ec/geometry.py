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
HUMAN_OUT = ROOT / "data" / "plan" / "human_geometry.npz"
FLYEM = Path.home() / "code" / "games" / "lostvale" / "external" / "connectome" / "male-cns-v1.0"
VOXEL_NM = 8.0                       # FlyEM's voxel
VOXEL = 8.0                          # micrometres to a cube of the fly grid
HUMAN_VOXEL_MM = 2.5                 # millimetres to a cube of the 1.45 kg human cranial grid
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


def part_field(part_name, modes=MODES, human=False):
    """(U, lambda) of a part's field kernel, its leading `modes` modes."""
    path = HUMAN_OUT if human else OUT
    if not path.exists():
        cmd = "build-human" if human else "build"
        raise FileNotFoundError(f"{path} is missing: build it with `python -m ec.geometry {cmd}`")
    g = np.load(path)
    return g[f"{part_name}_u"][:, :modes], g[f"{part_name}_lam"][:modes]


def brain_field(modes=MODES, human=False):
    return part_field("brain", modes, human=human)


def load_human_geometry(part_name="brain", modes=MODES):
    """Load full human-scaled 3D geometry for a part: ephaptic (U, lam), 3D human anatomical
    coordinates [n, 3] in meters, human neuron population counts [n], role ids [n], and
    regional synapse prior [n]."""
    if not HUMAN_OUT.exists():
        raise FileNotFoundError(f"{HUMAN_OUT} is missing: build it with `python -m ec.geometry build-human`")
    g = np.load(HUMAN_OUT)
    out = {
        "field": (g[f"{part_name}_u"][:, :modes], g[f"{part_name}_lam"][:modes]),
        "pos_m": g[f"{part_name}_pos_m"],
        "human_cells": g[f"{part_name}_human_cells"],
        "roles": g[f"{part_name}_roles"],
        "syn_prior": g[f"{part_name}_syn_prior"],
        "mass_share": g[f"{part_name}_mass_share"],
    }
    return out


def _field_from_human_coords(n, rows, xyz_m, vals, voxel_m, log=print, device="cuda"):
    """Compute exact 3D FFT volume-conductor kernel K [n, n] (ohms) on human anatomical coordinates."""
    import torch
    lo = xyz_m.min(0)
    idx = np.floor((xyz_m - lo) / voxel_m).astype(np.int64)
    box = idx.max(0) + 1
    # Merge duplicate (kind, human_voxel) entries
    flat_vox = np.ravel_multi_index((idx[:, 0], idx[:, 1], idx[:, 2]), tuple(int(b) for b in box))
    n_vox = int(np.prod(box))
    key = rows * n_vox + flat_vox
    order = np.argsort(key, kind="stable")
    key, vals_s = key[order], vals[order]
    u, first = np.unique(key, return_index=True)
    merged_vals = np.add.reduceat(vals_s, first)
    m_rows = u // n_vox
    m_vox = u % n_vox
    sums = np.bincount(m_rows, weights=merged_vals, minlength=n)
    missing = int((sums == 0).sum())
    if missing:
        log(f"  {missing} kinds without synapse sites: no field coupling")
    merged_vals = merged_vals / np.maximum(sums[m_rows], 1e-30)
    starts = np.searchsorted(m_rows, np.arange(n + 1))
    log(f"  {n} kinds over human box {tuple(int(b) for b in box)} ({voxel_m*1e3:.1f} mm voxels), {len(merged_vals)} entries")

    dev = torch.device(device)
    size = tuple(int(2 * b) for b in box)
    axes = [torch.fft.fftfreq(s, d=1.0 / s, device=dev).double() for s in size]
    gx, gy, gz = torch.meshgrid(*axes, indexing="ij")
    r = torch.sqrt(gx * gx + gy * gy + gz * gz) * voxel_m
    green = 1.0 / (4.0 * np.pi * SIGMA_TISSUE * r.clamp_min(1e-30))
    green[0, 0, 0] = _cube_self_mean() / (4.0 * np.pi * SIGMA_TISSUE * voxel_m)
    green_f = torch.fft.rfftn(green.float(), s=size)
    del green, r, gx, gy, gz

    d = torch.sparse_coo_tensor(
        torch.tensor(np.stack([m_rows, m_vox])),
        torch.tensor(merged_vals, dtype=torch.float32),
        (n, n_vox),
    ).coalesce().to(dev).to_sparse_csr()
    rows_d = torch.tensor(m_rows, device=dev)
    vox_d = torch.tensor(m_vox, device=dev)
    vals_d = torch.tensor(merged_vals, dtype=torch.float32, device=dev)
    k = torch.zeros(n, n, dtype=torch.float64, device=dev)
    chunk = 8
    began = time.time()
    for j0 in range(0, n, chunk):
        j1 = min(n, j0 + chunk)
        block = torch.zeros(j1 - j0, *[int(b) for b in box], device=dev)
        a0, a1 = int(starts[j0]), int(starts[j1])
        block.view(j1 - j0, -1).index_put_((rows_d[a0:a1] - j0, vox_d[a0:a1]), vals_d[a0:a1], accumulate=True)
        if j0 % (chunk * 100) == 0:
            log(f"    kinds {j0}/{n}, {time.time() - began:.0f} s")
        phi = torch.fft.irfftn(torch.fft.rfftn(block, s=size) * green_f, s=size)[:, :box[0], :box[1], :box[2]]
        k[:, j0:j1] = (d @ phi.reshape(j1 - j0, -1).t().contiguous()).double()
    k = 0.5 * (k + k.t())
    return k.cpu().numpy()


def build_human():
    """Morph all 357M FlyEM synapse sites into Ragnavoxel's 1.45 kg human 3D brain anatomy
    (Nerves.cpp + Connectome.cpp), preserving local FlyEM topography within each human lobe
    and lateralization (L/R/bilateral), then solve the 3D volume-conductor ephaptic field."""
    from .human_anatomy import BRAIN_ROLES, CORD_SPEC, EYE_SPEC, HUMAN_REGIONS, build_human_wiring
    from .plan import BODY, BRAIN, EYE, PART_NAMES
    log = lambda m: print(m, flush=True)
    plan, kinds, cubes, counts, lo, shape = bin_sites(log)
    hw = build_human_wiring(plan)
    # Recover FlyEM 3D cube centers (x, y, z) for every binned (kind, cube)
    zyx = np.stack(np.unravel_index(cubes, tuple(int(x) for x in shape)), 1).astype(np.float64)
    # FlyEM axes: column order in bin_sites was (x, y, z) -> zyx[:, 0]=x, [:, 1]=y, [:, 2]=z
    fly_xyz = zyx.copy()

    out = {"voxel_mm": HUMAN_VOXEL_MM, "sigma_tissue": SIGMA_TISSUE}
    for part in (EYE, BRAIN, BODY):
        pname = PART_NAMES[part]
        members = plan.of_part[part]
        n = len(members)
        log(f"mapping {pname} ({n} kinds) into 1.45 kg human 3D anatomy...")
        place = np.full(plan.kinds, -1, np.int64)
        place[members] = np.arange(n)
        keep = place[kinds] >= 0
        p_rows = place[kinds[keep]]
        p_xyz = fly_xyz[keep]
        p_vals = counts[keep].astype(np.float64)
        p_roles = hw["roles"][members]
        p_sides = np.array([plan.names[g].side for g in members], dtype=np.int64)

        # Map each (kind, site) into its exact human anatomical region ellipsoid
        human_xyz = np.zeros_like(p_xyz)
        kind_pos = np.zeros((n, 3), dtype=np.float32)

        if part == EYE:
            groups = [("Eye", np.arange(n), EYE_SPEC)]
            voxel_m = 0.0015  # 1.5 mm retinal/ocular grid
        elif part == BODY:
            # Separate Cerebellum (Coordination, VNC intrinsic) vs Spinal Cord (motor/sensory)!
            coord_idx = np.nonzero(p_roles == BRAIN_ROLES.index("Coordination"))[0]
            cord_idx = np.nonzero(p_roles != BRAIN_ROLES.index("Coordination"))[0]
            groups = []
            if len(coord_idx):
                groups.append(("Coordination", coord_idx, HUMAN_REGIONS["Coordination"]))
            if len(cord_idx):
                groups.append(("Cord", cord_idx, CORD_SPEC))
            voxel_m = 0.008   # 8 mm cord + cerebellum grid
        else:
            groups = []
            for r_idx, r_name in enumerate(BRAIN_ROLES):
                idx = np.nonzero(p_roles == r_idx)[0]
                if len(idx):
                    groups.append((r_name, idx, HUMAN_REGIONS[r_name]))
            voxel_m = HUMAN_VOXEL_MM * 1e-3  # 2.5 mm human cranial grid

        # Expand bilateral (side == 0) sites to both left and right hemispheres when region is bilateral
        out_rows, out_xyz, out_vals = [], [], []
        for gname, g_idx, spec in groups:
            in_g = np.isin(p_rows, g_idx)
            cx, cy, cz = spec.center_r
            rx, ry, rz = spec.radii
            if in_g.any():
                pts = p_xyz[in_g]
                w_pts = p_vals[in_g]
                # Weighted robust standardization (mean +/- 2.5 std -> [-1, +1] inside ellipsoid)
                mu = np.average(pts, axis=0, weights=w_pts)
                var = np.average((pts - mu) ** 2, axis=0, weights=w_pts)
                sd = np.sqrt(np.maximum(var, 1e-6))
                norm = np.tanh((pts - mu) / (2.0 * sd))  # smooth map into (-1, 1)^3 preserving local order
                r_g = p_rows[in_g]
                side_g = p_sides[r_g]
                if spec.bilateral_sep:
                    # Right-only (side==2) -> +cx, Left-only (side==1) -> -cx, Bilateral (side==0) -> both halves
                    is_l = side_g == 1
                    is_r = side_g == 2
                    is_b = side_g == 0
                    for mask, sign, w_mult in ((is_r, 1.0, 1.0), (is_l, -1.0, 1.0), (is_b, 1.0, 0.5), (is_b, -1.0, 0.5)):
                        if not mask.any():
                            continue
                        mapped = np.empty((int(mask.sum()), 3), dtype=np.float64)
                        mapped[:, 0] = sign * cx + norm[mask, 0] * rx
                        mapped[:, 1] = cy + norm[mask, 1] * ry
                        mapped[:, 2] = cz + norm[mask, 2] * rz
                        out_rows.append(r_g[mask])
                        out_xyz.append(mapped)
                        out_vals.append(w_pts[mask] * w_mult)
                else:
                    mapped = np.empty_like(norm)
                    mapped[:, 0] = norm[:, 0] * rx
                    mapped[:, 1] = cy + norm[:, 1] * ry
                    mapped[:, 2] = cz + norm[:, 2] * rz
                    out_rows.append(r_g)
                    out_xyz.append(mapped)
                    out_vals.append(w_pts)
            # Default centroid for any kind without synapse sites
            for k_local in g_idx:
                sgn = -1.0 if p_sides[k_local] == 1 else (1.0 if p_sides[k_local] == 2 else 0.0)
                kind_pos[k_local] = (sgn * cx if spec.bilateral_sep else 0.0, cy, cz)

        all_rows = np.concatenate(out_rows)
        all_xyz = np.concatenate(out_xyz)
        all_vals = np.concatenate(out_vals)
        # Compute exact weighted 3D human centroid per kind
        for d_ax in range(3):
            num = np.bincount(all_rows, weights=all_xyz[:, d_ax] * all_vals, minlength=n)
            den = np.bincount(all_rows, weights=all_vals, minlength=n)
            ok = den > 0
            kind_pos[ok, d_ax] = (num[ok] / den[ok]).astype(np.float32)

        k_mat = _field_from_human_coords(n, all_rows, all_xyz, all_vals, voxel_m, log)
        u, lam, ohms, held = modes_of(k_mat)
        log(f"  Human {pname} K: {ohms:.3e} ohms at largest mode; {len(lam)} modes hold {100 * held:.2f}% of Frobenius norm")
        out[f"{pname}_u"] = u
        out[f"{pname}_lam"] = lam
        out[f"{pname}_ohms"] = ohms
        out[f"{pname}_held"] = held
        out[f"{pname}_pos_m"] = kind_pos
        out[f"{pname}_human_cells"] = hw["human_neurons"][members].astype(np.float32)
        out[f"{pname}_roles"] = p_roles.astype(np.int32)
        out[f"{pname}_syn_prior"] = hw["syn_prior"][members].astype(np.float32)
        out[f"{pname}_mass_share"] = hw["mass_share"][members].astype(np.float32)

    HUMAN_OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(HUMAN_OUT, **out)
    log(f"wrote {HUMAN_OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "build-human"])
    a = ap.parse_args()
    sys.exit(build() if a.what == "build" else build_human())
