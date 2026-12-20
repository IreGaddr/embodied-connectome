"""Verification suite for the Embodied Connectome (run on GPU: pytest tests)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ec import data
from ec.codec import LENGTH, LEVELS, Codec
from ec.mind import ConnectomeMind, MindConfig, ncm_block_causal_mask, ncm_level_ids
from ec.pattern import MushroomBody, PatternSynapses, fly_kenyon_cells
from ec.plan import BRAIN, Plan

PLAN = ROOT / "data" / "plan" / "plan.rvmp"
CONNECTOME = ROOT / "data" / "plan" / "fly_connectome.rvcn"
GEOMETRY = ROOT / "data" / "plan" / "geometry.npz"
LESSONS_TEST = Path.home() / "code/games/lostvale/external/mind-work/lessons_test.rvml"
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")


@pytest.fixture(scope="module")
def plan():
    return Plan(PLAN, CONNECTOME)


def test_plan_names_match(plan):
    mb = plan.mushroom_body()
    assert len(mb["kc"]) == 15 and len(mb["apl"]) == 1 and len(mb["mbon"]) > 20 and len(mb["dan"]) > 20
    assert fly_kenyon_cells(plan)[0] > 3000


def test_fill_mask():
    t = torch.tensor([5, 6, 0, 0, 0] + [7] * 19 + [8] * 23 + [0])
    m = data.fill_mask(t)
    assert m.tolist()[:3] == [False, False, False]
    assert m[3:24].all() and not m[24:].any()


def test_ncm_block_causal_mask():
    """True arXiv:2610.14162 block-causal mask: level k sees levels 0..k, never > k."""
    mask = ncm_block_causal_mask(LEVELS)
    lv = torch.tensor(ncm_level_ids(LEVELS))
    for p in range(len(lv)):
        for q in range(len(lv)):
            assert bool(mask[p, q]) == bool(lv[q] <= lv[p])
    # Level 1 must see level 0 (not isolated!)
    assert mask[1, 0]
    # Level 0 must NOT see level 1
    assert not mask[0, 1]


def test_codec_nested_dropout_and_refiners():
    torch.manual_seed(0)
    c = Codec(256, width=64, latent=16, codes=32, layers=2, heads=4)
    x = torch.randint(0, 256, (4, LENGTH))
    full, coarse, ids, commit = c(x, learn=True, nested_level=2)
    assert full.shape == (4, LENGTH, 256) and coarse.shape == (4, LENGTH, 256)
    assert [i.shape for i in ids] == [(4, n) for n in LEVELS]
    running = c.running(ids)
    assert len(running) == len(LEVELS)
    assert torch.allclose(running[0], torch.zeros_like(running[0]))
    last_contrib = c._refine_level(len(LEVELS) - 1, c.book[-1][ids[-1]].float())
    assert torch.allclose(running[-1] + last_contrib, c.from_codes(ids), atol=1e-5)


@cuda
def test_pattern_sparsity_and_held(plan):
    body = MushroomBody(plan, PatternSynapses(density=1.0, winners=0.05)).cuda()
    near = torch.randn(2, 5, plan.size[BRAIN], device="cuda")
    fired = body.fire(near)
    k = int(round(0.05 * body.cells))
    assert ((fired > 0).sum(-1) <= k).all() and ((fired > 0).sum(-1) >= k - 1).all()
    part = body.fire(near, held=0.5)
    assert (part[..., body.cells // 2 + 1:] == 0).all()


@cuda
def test_language_share_drops_connections(plan):
    torch.manual_seed(0)
    cfg = MindConfig(thoughts=3, hops=1, pattern_hops=(), checkpoint=False, embodied=False, ephaptic=False)
    mind = ConnectomeMind(plan, 1024, 64, 256, cfg).cuda().eval()
    syn = mind.hops[0].within
    assert syn.held(128) < syn.held(256)
    assert syn.held(256) == syn.connections


def test_membrane_exact_step_and_bounds():
    from ec.biophysics import E_EXCITE, E_QUIET, Membrane
    torch.manual_seed(0)
    n = 64
    m = Membrane(n, np.full(n, 10.0)).double()
    v = torch.rand(3, n, dtype=torch.float64) * 1.2 - 0.15
    ge, gi = torch.rand(3, n, dtype=torch.float64) * 3, torch.rand(3, n, dtype=torch.float64) * 3
    current = torch.randn(3, n, dtype=torch.float64) * 0.2
    exact = m.step(v, ge, gi, current)
    leak = torch.nn.functional.softplus(m.leak_raw) + 1e-3
    step = torch.nn.functional.softplus(m.step_raw)
    fine = v.clone()
    k = 20000
    for _ in range(k):
        fine = fine + (step / k) * (leak * -fine + ge * (E_EXCITE - fine) + gi * (E_QUIET - fine) + current)
    assert torch.allclose(exact, fine, atol=1e-4)
    big = m.step(torch.full((2, n), 0.5, dtype=torch.float64), torch.full((2, n), 50.0, dtype=torch.float64),
                 torch.full((2, n), 50.0, dtype=torch.float64), torch.zeros(2, n, dtype=torch.float64))
    assert (big <= E_EXCITE).all() and (big >= E_QUIET).all()


def test_membrane_noise_shrinks_with_cells():
    from ec.biophysics import Membrane
    torch.manual_seed(0)
    few, many = Membrane(1, [1.0]), Membrane(1, [10000.0])
    z = torch.zeros(20000, 1)
    g = torch.zeros(20000, 1)
    spread_few = (few.step(z, g, g, g, noisy=True) - few.step(z, g, g, g)).std()
    spread_many = (many.step(z, g, g, g, noisy=True) - many.step(z, g, g, g)).std()
    assert 80 < float((spread_few / spread_many).detach()) < 120


def test_membrane_step_gradients():
    from ec.biophysics import E_EXCITE, E_QUIET, _Current, _Step
    torch.manual_seed(0)
    shape = (3, 5, 16)
    v, ge, gi, cur = (torch.randn(shape, dtype=torch.float64, requires_grad=True) for _ in range(4))
    leak = (torch.rand(16, dtype=torch.float64) + 0.5).requires_grad_()
    k = (torch.rand(16, dtype=torch.float64) + 0.2).requires_grad_()
    assert torch.autograd.gradcheck(_Step.apply, (v, ge, gi, cur, leak, k))
    assert torch.autograd.gradcheck(_Current.apply, (v, ge, gi, cur, leak))
    e, i = torch.relu(ge), torch.relu(gi)
    total = leak + e + i
    settle = (e * E_EXCITE + i * E_QUIET + cur) / total
    plain = settle + (v - settle) * torch.exp(-k * total)
    assert torch.allclose(plain, _Step.apply(v, ge, gi, cur, leak, k))


def test_conductances_split_by_sign(plan):
    from ec.connectome import Synapses
    syn = Synapses(plan, False)
    with torch.no_grad():
        syn.raw.normal_()
    rates = torch.rand(2, plan.size[BRAIN])
    e, i = syn.conductances(rates)
    assert (e >= 0).all() and (i >= 0).all()
    signed = syn(rates)
    assert ((e - i) - signed).abs().max() < 2e-3 * float(torch.maximum(e.abs().max(), i.abs().max()))


@cuda
def test_hop0_active_and_no_saturation(plan):
    """Guards against dead Hop 0 and 90% sigmoid saturation in living membrane hops."""
    torch.manual_seed(0)
    cfg = MindConfig(thoughts=3, hops=3, rank=128, d_attn=128, heads=4, entry=128, read=128,
                     pattern_hops=(1,), pattern=PatternSynapses(density=0.5),
                     checkpoint=False, embodied=False, ephaptic=GEOMETRY.exists())
    mind = ConnectomeMind(plan, 1024, 64, 256, cfg).cuda().eval()
    tokens = torch.randint(1, 1024, (2, 48), device="cuda")
    with torch.no_grad():
        x = mind._enter_brain(mind.word(tokens))
        cos_t, sin_t = mind._rot(48, tokens.device)
        for h, hop in enumerate(mind.hops):
            r = hop.rates(x).float()
            tok_std = r.std(dim=(0, 1)).mean().item()
            sat = ((r < 0.01) | (r > 0.99)).float().mean().item()
            assert tok_std > 0.02, f"hop {h} is dead (tok_std={tok_std})"
            assert sat < 0.15, f"hop {h} is saturated ({100*sat:.1f}%)"
            x = hop.forward_seq(x, cos_t[:48], sin_t[:48], is_causal=True, pattern=mind._body(h), pattern_state={"held": 1.0, "noisy": False})


@cuda
def test_tokens_strictly_causal(plan):
    torch.manual_seed(0)
    cfg = MindConfig(thoughts=3, hops=2, rank=128, d_attn=128, heads=4, entry=128, read=128,
                     pattern_hops=(1,), pattern=PatternSynapses(density=0.5),
                     checkpoint=False, embodied=False, ephaptic=False)
    mind = ConnectomeMind(plan, 1024, 64, 256, cfg).cuda().eval()
    tokens = torch.randint(1, 1024, (1, 48), device="cuda")
    later = tokens.clone()
    later[:, 20:] = torch.randint(1, 1024, (1, 28), device="cuda")
    with torch.no_grad():
        a = mind.forward_tokens(tokens, noisy=False)
        b = mind.forward_tokens(later, noisy=False)
    assert torch.allclose(a[:, :20], b[:, :20], atol=1e-4)
    assert not torch.allclose(a[:, 20:], b[:, 20:], atol=1e-4)


@cuda
def test_ncm_think_level_matches_forward_concepts(plan):
    """Step-by-step KV-cached NCM inference (`think_level`) matches parallel block-causal
    `forward_concepts` across all 8 levels!"""
    torch.manual_seed(0)
    codec = Codec(1024, width=64, latent=32, codes=64, layers=2, heads=4).cuda().eval()
    cfg = MindConfig(thoughts=3, hops=2, rank=128, d_attn=128, heads=4, entry=128, read=128,
                     pattern_hops=(1,), pattern=PatternSynapses(density=0.5),
                     checkpoint=False, embodied=False, ephaptic=GEOMETRY.exists())
    mind = ConnectomeMind(plan, 1024, codec.latent, codec.codes, cfg, levels=codec.levels).cuda().eval()
    tokens = torch.randint(1, 1024, (1, 3 * LENGTH), device="cuda")
    ids, _ = codec.codes_of(tokens[:, 2 * LENGTH:3 * LENGTH])
    so_far = codec.running(ids)
    with torch.no_grad():
        _, ctx_kvs = mind.forward_tokens(tokens[:, :2 * LENGTH], return_kvs=True, noisy=False)
        par_outs = mind.forward_concepts(ctx_kvs, thought_idx=2, so_far=so_far, noisy=False)
        kv_cache = mind.remember(tokens[:, :2 * LENGTH])
        for lv in range(len(LEVELS)):
            step_logits, kv_cache = mind.think_level(kv_cache, 2 * LENGTH, lv, so_far[lv])
            assert torch.allclose(step_logits, par_outs[lv], atol=2e-3, rtol=2e-3), f"mismatch at level {lv}"


def test_lesson_columns_zero_leakage():
    """Explicitly guards against future-token leakage in Ragnavoxel embodied lessons."""
    from ec.body import LessonColumns
    from ec.plan import BRAIN
    cols = LessonColumns()
    for thinking in (True, False):
        m = cols.allowed(3, "cpu", thinking=thinking)[(BRAIN, BRAIN)]
        # 1. Spoken pieces MUST be strictly causal (0% upper triangle!)
        sp = m[cols.spoken_at:, cols.spoken_at:]
        assert not torch.triu(sp, diagonal=1).any(), "LEAKAGE: spoken pieces see future spoken pieces!"
        # 2. Spoken pieces MUST NEVER see NCM concept columns!
        assert not m[cols.spoken_at:, cols.ncm_at:cols.spoken_at].any(), "LEAKAGE: spoken pieces see target NCM codes!"
        # 3. NCM concept levels MUST be strictly block-causal!
        ncm = m[cols.ncm_at:cols.spoken_at, cols.ncm_at:cols.spoken_at]
        assert torch.equal(ncm, ncm_block_causal_mask(LEVELS))


def test_lessons_read():
    from ec import lessons as L
    s = L.Lessons(LESSONS_TEST)
    assert s.lessons == 300 and s.beats == 7
    x = s.senses([(0, 1), (299, 6)])
    assert x.shape == (2, L.SENSE_NUMBERS) and np.abs(x).max() <= 1.0
    m = s.motor([(0, 1)], 3)
    assert m.shape == (1, L.MOTOR_NUMBERS)


@cuda
def test_embodied_lesson_learns_without_leakage(plan):
    """Embodied beat propagates gradients through eyes, body, and brain AND has zero spoken leakage."""
    from ec.bench.score import OurTokens
    from ec.body import lesson_forward, lesson_loss
    from ec.lessons import LessonTeacher, Lessons
    torch.manual_seed(0)
    codec = Codec(16384, width=128, latent=32, codes=128, layers=2, heads=4).cuda().eval()
    cfg = MindConfig(thoughts=3, hops=2, rank=128, d_attn=128, heads=4, entry=128, read=128,
                     pattern_hops=(1,), pattern=PatternSynapses(density=0.5),
                     checkpoint=False, ephaptic=GEOMETRY.exists())
    mind = ConnectomeMind(plan, codec.vocab, codec.latent, codec.codes, cfg, levels=codec.levels).cuda()
    teacher = LessonTeacher(codec, OurTokens())
    s = Lessons(LESSONS_TEST)

    # Leakage check: changing piece_targets[:, 10:] must not change piece_logits[:, :11]
    mind.eval()
    b1 = teacher.batch(s, [(0, 2), (5, 3)], 0, True, corrupt=False)
    b2 = dict(b1, piece_targets=b1["piece_targets"].clone())
    b2["piece_targets"][:, 10:] = torch.randint(1, 16384, b2["piece_targets"][:, 10:].shape, device="cuda")
    with torch.no_grad():
        _, p1, _, _ = lesson_forward(mind, b1, 0, True)
        _, p2, _, _ = lesson_forward(mind, b2, 0, True)
    assert torch.allclose(p1[:, :11], p2[:, :11], atol=1e-4)
    assert not torch.allclose(p1[:, 11:], p2[:, 11:], atol=1e-4)

    # Gradient check through eyes, body, and brain
    mind.train()
    for thinking, slot in ((True, 0), (False, 3)):
        mind.zero_grad(set_to_none=True)
        loss, stats = lesson_loss(mind, teacher, s, [(0, 2), (5, 3)], slot, thinking, 0.8)
        assert torch.isfinite(loss)
        loss.backward()
        hop = mind.body.hops[0]
        assert mind.hops[0].within.raw.grad is not None and mind.hops[0].within.raw.grad.abs().sum() > 0
        assert hop.eye.within.raw.grad is not None and hop.eye.within.raw.grad.abs().sum() > 0
        assert hop.body.within.raw.grad is not None and hop.body.within.raw.grad.abs().sum() > 0


def test_human_geometry_and_cortical_expansion(plan):
    """Verify full 1.45 kg human 3D cranial geometry and Nerves.cpp regional cortical expansion."""
    from ec.geometry import HUMAN_OUT, load_human_geometry
    from ec.human_anatomy import cortical_region_groups
    assert HUMAN_OUT.exists(), "human_geometry.npz should be built"
    hg = load_human_geometry("brain")
    pos = hg["pos_m"]
    assert pos.shape == (plan.size[BRAIN], 3)
    # Human cranium extent: ~12-18 cm AP, ~10-15 cm ML, ~8-13 cm SI (in meters!)
    span = pos.max(0) - pos.min(0)
    assert 0.08 < span[0] < 0.20 and 0.10 < span[1] < 0.22 and 0.06 < span[2] < 0.18, f"unexpected human brain span: {span}"
    groups = dict((name, rk) for name, _, rk in cortical_region_groups(plan, total_rank=384))
    # Frontal cortex (Planning, 33.5% mass) must get far more cortical capacity than Olfactory bulb (Smell, 0.01%)!
    assert groups["Planning"] >= 4 * groups["Smell"], f"expected human encephalization: {groups}"
    assert groups["Hearing"] > groups["Smell"] and groups["BodySense"] > groups["Smell"]


def test_wsd_target_schedule():
    """TargetSchedule warms up, holds stable LR until target_nats or plateau, then cosine-decays cleanly."""
    from ec.run import TargetSchedule

    # 1. Target-loss trigger + state save/restore
    s = TargetSchedule(peak=1e-3, warmup=10, floor=0.05, cooldown_frac=0.1, min_cooldown=20)
    assert abs(s(0) - 1e-4) < 1e-9
    assert abs(s(9) - 1e-3) < 1e-9
    assert abs(s(500) - 1e-3) < 1e-9
    assert not s.observe_val(250, 4.2, target_nats=3.6, patience=4)
    assert s.phase == "stable"
    assert s.observe_val(500, 3.58, target_nats=3.6, patience=4)
    assert s.phase == "cooldown" and s.cooldown_start == 500 and s.cooldown_len == 50
    assert abs(s(500) - 1e-3) < 1e-9
    assert s(525) < 1e-3 and s(525) > 5e-5
    assert abs(s(550) - 5e-5) < 1e-9
    assert not s.finished(549) and s.finished(550)

    # Restore into fresh scheduler
    s2 = TargetSchedule(peak=1e-3, warmup=10, floor=0.05, cooldown_frac=0.1, min_cooldown=20)
    s2.restore(s.state())
    assert s2.phase == "cooldown" and abs(s2(525) - s(525)) < 1e-12 and s2.finished(550)

    # 2. Plateau trigger
    p = TargetSchedule(peak=1e-3, warmup=10, cooldown_steps=30)
    assert not p.observe_val(100, 4.00, patience=3, min_delta=0.01)
    assert not p.observe_val(200, 3.995, patience=3, min_delta=0.01)  # < min_delta -> bad_evals=1
    assert not p.observe_val(300, 3.994, patience=3, min_delta=0.01)  # bad_evals=2
    assert p.observe_val(400, 3.993, patience=3, min_delta=0.01)      # bad_evals=3 -> trigger!
    assert p.phase == "cooldown" and p.cooldown_len == 30 and p.finished(430)


def test_human_cortical_expansion_perm_matches_scatter(plan):
    """Single-permutation HumanCorticalExpansion fast path matches per-region index_copy exactly."""
    from ec.connectome import HumanCorticalExpansion
    from ec.human_anatomy import cortical_region_groups

    groups = cortical_region_groups(plan, total_rank=128)
    mod = HumanCorticalExpansion(groups, plan.size[BRAIN], depth=4).cuda().eval()
    assert mod._full_partition
    x = torch.randn(2, 16, plan.size[BRAIN], device="cuda")
    with torch.no_grad():
        fast = mod(x)
        mod._full_partition = False
        ref = mod(x)
    assert torch.allclose(fast, ref, atol=1e-5, rtol=1e-5)


def test_compile_hops_and_clean_state_dict(plan):
    """Compiled ConnectomeMind matches eager outputs and saves portable unprefixed checkpoints."""
    torch.manual_seed(0)
    cfg = MindConfig(
        hops=2, rank=64, cortical_rank=64, d_attn=128, heads=4, entry=128, read=128,
        pattern_hops=(1,), pattern=PatternSynapses(density=0.5, compartments=32),
        checkpoint=True, embodied=False, human_geometry=True,
    )
    m = ConnectomeMind(plan, 512, 128, 64, cfg, levels=LEVELS).cuda().eval()
    toks = torch.randint(0, 512, (2, 24), device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        eager_out = m.forward_tokens(toks, noisy=False)

    m.compile_hops()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        comp_out = m.forward_tokens(toks, noisy=False)
    assert torch.allclose(eager_out.float(), comp_out.float(), atol=5e-2, rtol=5e-2)

    # Portable checkpoint keys (no `_orig_mod.` prefix) load cleanly into a fresh uncompiled model
    sd = m.clean_state_dict()
    assert not any("_orig_mod" in k for k in sd)
    m2 = ConnectomeMind(plan, 512, 128, 64, cfg, levels=LEVELS).cuda()
    m2.load_state_dict(sd, strict=True)


