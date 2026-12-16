"""What the Embodied Connectome must hold to (run on the GPU: pytest tests)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ec import data
from ec.codec import LENGTH, THOUGHT_LEVELS, Codec
from ec.mind import GROUP, ConnectomeMind, Masks, MindConfig, level_columns
from ec.pattern import MushroomBody, PatternSynapses, fly_kenyon_cells
from ec.plan import BRAIN, Plan

PLAN = ROOT / "data" / "plan" / "plan.rvmp"
CONNECTOME = ROOT / "data" / "plan" / "fly_connectome.rvcn"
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


def test_masks_shape_and_sight():
    masks = Masks().get("cpu", 3, [1, 2, 3])
    assert masks["mm"].shape == (36, 36) and masks["gm"].shape == (3, 36) and masks["gg"].shape == (GROUP, GROUP)
    # the first group sees only the first memory
    assert torch.isfinite(masks["gm"][0, :12]).all() and torch.isinf(masks["gm"][0, 12:]).all()
    # a memory never sees a later one
    assert torch.isinf(masks["mm"][0, 12:]).all() and torch.isfinite(masks["mm"][35]).all()
    # heard columns never see thought columns; a level sees heard and itself only
    gg = masks["gg"]
    assert torch.isinf(gg[:LENGTH, LENGTH:]).all()
    first = LENGTH  # level 0's one column
    assert torch.isfinite(gg[first, :LENGTH]).all() and torch.isfinite(gg[first, first]) and torch.isinf(gg[first, first + 1:]).all()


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
def test_think_matches_forward(plan):
    """Run a level at a time with the memory kept, the mind gives what it gives taught all at once."""
    torch.manual_seed(0)
    codec = Codec(16384).cuda().eval()
    cfg = MindConfig(thoughts=4, hops=2, pattern_hops=(1,), pattern=PatternSynapses(density=0.5), checkpoint=False, living=False, embodied=False, ephaptic=False)
    mind = ConnectomeMind(plan, 16384, codec.latent, codec.codes, cfg).cuda().eval()
    b = 1
    tokens = torch.randint(1, 16384, (b, 4, LENGTH), device="cuda")
    ids, total = codec.codes_of(tokens.view(-1, LENGTH))
    ids = [i.view(b, 4, -1) for i in ids]
    total = total.view(b, 4, LENGTH, -1)
    running = codec.running([i[:, 1:].reshape(b * 3, -1) for i in ids])
    so_far = [r.view(b, 3, LENGTH, -1) for r in running]
    when = torch.arange(1, 4, device="cuda")
    spoken = tokens[:, 1:]
    with torch.no_grad():
        outs, val = mind(total[:, :3], tokens[:, :3], so_far, when, spoken=spoken, memory_pieces=tokens[:, :3])
        kept = mind.remember(total[:, :3], pieces=tokens[:, :3])
        for level in range(len(THOUGHT_LEVELS)):
            o, _ = mind.think(kept, tokens[:, 2], [so_far[level][:, 2]], [level], spoken=spoken[:, 2])
            assert torch.allclose(o[0], outs[level][:, 2], atol=2e-2, rtol=2e-2), level
        _, v = mind.think(kept, tokens[:, 2], [s[:, 2] for s in so_far], list(range(len(THOUGHT_LEVELS))), spoken=spoken[:, 2])
        assert torch.allclose(v, val[:, 2], atol=2e-2)


@cuda
def test_language_share_drops_connections(plan):
    torch.manual_seed(0)
    cfg = MindConfig(thoughts=3, hops=1, pattern_hops=(), checkpoint=False, embodied=False, ephaptic=False)
    mind = ConnectomeMind(plan, 16384, 64, 1024, cfg).cuda().eval()
    syn = mind.hops[0].within
    assert syn.held(128) < syn.held(256)
    assert syn.held(256) == syn.connections


# --- the living cells ---

def test_membrane_exact_step_and_bounds():
    """Exponential Euler is exact for held conductances (against a fine forward Euler), and with
    no other current the potential stays between the quieting and excitatory reversals."""
    from ec.biophysics import E_EXCITE, E_QUIET, Membrane
    torch.manual_seed(0)
    n = 64
    m = Membrane(n, np.full(n, 10.0)).double()
    v = torch.rand(3, n, dtype=torch.float64) * 1.2 - 0.15
    ge, gi = torch.rand(3, n, dtype=torch.float64) * 3, torch.rand(3, n, dtype=torch.float64) * 3
    current = torch.randn(3, n, dtype=torch.float64) * 0.2
    exact = m.step(v, ge, gi, current)
    leak = torch.nn.functional.softplus(m.leak_raw)
    step = torch.nn.functional.softplus(m.step_raw)
    fine = v.clone()
    k = 20000
    for _ in range(k):
        fine = fine + (step / k) * (leak * -fine + ge * (E_EXCITE - fine) + gi * (E_QUIET - fine) + current)
    assert torch.allclose(exact, fine, atol=1e-4)
    big = m.step(torch.full((2, n), 0.5, dtype=torch.float64), torch.full((2, n), 50.0, dtype=torch.float64), torch.full((2, n), 50.0, dtype=torch.float64), torch.zeros(2, n, dtype=torch.float64))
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


def test_conductances_split_by_sign(plan):
    from ec.connectome import Synapses
    syn = Synapses(plan, False)
    with torch.no_grad():
        syn.raw.normal_()
    rates = torch.rand(2, plan.size[BRAIN])
    e, i = syn.conductances(rates)
    assert (e >= 0).all() and (i >= 0).all()
    signed = syn(rates)
    # (the reference product works in half precision, each factor scaled to its own largest)
    assert ((e - i) - signed).abs().max() < 2e-3 * float(torch.maximum(e.abs().max(), i.abs().max()))


@cuda
def test_living_think_matches_forward(plan):
    """The living mind, a level at a time with the memory kept, gives what it gives taught all at
    once (no noise when scoring)."""
    torch.manual_seed(0)
    codec = Codec(16384).cuda().eval()
    cfg = MindConfig(thoughts=4, hops=2, pattern_hops=(1,), pattern=PatternSynapses(density=0.5), checkpoint=False, embodied=False, ephaptic=GEOMETRY.exists())
    mind = ConnectomeMind(plan, 16384, codec.latent, codec.codes, cfg).cuda().eval()
    assert mind.living
    b = 1
    tokens = torch.randint(1, 16384, (b, 4, LENGTH), device="cuda")
    ids, total = codec.codes_of(tokens.view(-1, LENGTH))
    ids = [i.view(b, 4, -1) for i in ids]
    total = total.view(b, 4, LENGTH, -1)
    running = codec.running([i[:, 1:].reshape(b * 3, -1) for i in ids])
    so_far = [r.view(b, 3, LENGTH, -1) for r in running]
    when = torch.arange(1, 4, device="cuda")
    spoken = tokens[:, 1:]
    with torch.no_grad():
        outs, val = mind(total[:, :3], tokens[:, :3], so_far, when, spoken=spoken, memory_pieces=tokens[:, :3])
        kept = mind.remember(total[:, :3], pieces=tokens[:, :3])
        for level in range(len(THOUGHT_LEVELS)):
            o, _ = mind.think(kept, tokens[:, 2], [so_far[level][:, 2]], [level], spoken=spoken[:, 2])
            assert torch.allclose(o[0], outs[level][:, 2], atol=2e-2, rtol=2e-2), level
        _, v = mind.think(kept, tokens[:, 2], [s[:, 2] for s in so_far], list(range(len(THOUGHT_LEVELS))), spoken=spoken[:, 2])
        assert torch.allclose(v, val[:, 2], atol=2e-2)


def test_old_minds_load_static():
    old = {k: v for k, v in MindConfig().to_dict().items() if k not in ("living", "embodied", "ephaptic")}
    assert MindConfig.from_dict(MindConfig().to_dict()).living
    back = MindConfig.from_dict(old)
    assert not back.living and not back.embodied and not back.ephaptic


GEOMETRY = ROOT / "data" / "plan" / "geometry.npz"
LESSONS_TEST = Path.home() / "code/games/lostvale/external/mind-work/lessons_test.rvml"


def test_lessons_read():
    from ec import lessons as L
    s = L.Lessons(LESSONS_TEST)
    assert s.lessons == 300 and s.beats == 7
    x = s.senses([(0, 1), (299, 6)])
    assert x.shape == (2, L.SENSE_NUMBERS) and np.abs(x).max() <= 1.0
    m = s.motor([(0, 1)], 3)
    assert m.shape == (1, L.MOTOR_NUMBERS)
    parts = L.split_senses(x)
    assert parts["eye"].shape == (2, 2, L.RINGS, L.EYE_INPUTS) and parts["inner"].shape == (2, L.INNER_INPUTS)
    assert any(t for t in s.thought[0])


@cuda
def test_embodied_lesson_learns_through_every_part(plan):
    """A beat of a life through eyes, body and brain: every output is the right shape and the
    loss reaches the eyes', the body's and the brain's synapses."""
    from ec.bench.score import OurTokens
    from ec.body import lesson_loss
    from ec.lessons import LessonTeacher, Lessons
    from ec.teach import load_codec
    torch.manual_seed(0)
    codec = load_codec(ROOT / "runs" / "codec" / "codec.pt")
    cfg = MindConfig(thoughts=5, hops=2, pattern_hops=(1,), pattern=PatternSynapses(density=0.5), checkpoint=False, ephaptic=GEOMETRY.exists())
    mind = ConnectomeMind(plan, codec.vocab, codec.latent, codec.codes, cfg).cuda().train()
    teacher = LessonTeacher(codec, OurTokens())
    s = Lessons(LESSONS_TEST)
    for thinking, slot in ((True, 0), (False, 3)):
        mind.zero_grad(set_to_none=True)
        loss, stats = lesson_loss(mind, teacher, s, [(0, 2), (5, 3)], slot, thinking, 0.8)
        assert torch.isfinite(loss)
        loss.backward()
        hop = mind.body.hops[0]
        assert mind.hops[0].within.raw.grad is not None and mind.hops[0].within.raw.grad.abs().sum() > 0
        assert hop.eye.within.raw.grad is not None and hop.eye.within.raw.grad.abs().sum() > 0
        assert hop.body.within.raw.grad is not None and hop.body.within.raw.grad.abs().sum() > 0
        if thinking:
            assert "lesson_nats" in stats and stats["lesson_nats"] > 0
        else:
            assert mind.body.to_effort.weight.grad.abs().sum() > 0


@cuda
def test_spoken_pieces_see_only_those_before(plan):
    """A spoken piece's scores do not change when a later piece of its thought does, nor when the
    thought's codes do (the text's probability is the pieces' alone)."""
    torch.manual_seed(0)
    codec = Codec(16384).cuda().eval()
    cfg = MindConfig(thoughts=3, hops=2, pattern_hops=(), checkpoint=False, embodied=False, ephaptic=False)
    mind = ConnectomeMind(plan, 16384, codec.latent, codec.codes, cfg).cuda().eval()
    tokens = torch.randint(1, 16384, (1, 3, LENGTH), device="cuda")
    ids, total = codec.codes_of(tokens.view(-1, LENGTH))
    ids = [i.view(1, 3, -1) for i in ids]
    total = total.view(1, 3, LENGTH, -1)
    so_far = [r.view(1, 2, LENGTH, -1) for r in codec.running([i[:, 1:].reshape(2, -1) for i in ids])]
    when = torch.arange(1, 3, device="cuda")
    spoken = tokens[:, 1:].clone()
    with torch.no_grad():
        a, _ = mind(total[:, :2], tokens[:, :2], so_far, when, spoken=spoken, memory_pieces=tokens[:, :2])
        later = spoken.clone()
        later[:, :, 10:] = torch.randint(1, 16384, later[:, :, 10:].shape, device="cuda")
        b, _ = mind(total[:, :2], tokens[:, :2], so_far, when, spoken=later, memory_pieces=tokens[:, :2])
        other_codes = [torch.randn_like(x) for x in so_far]
        c, _ = mind(total[:, :2], tokens[:, :2], other_codes, when, spoken=spoken, memory_pieces=tokens[:, :2])
    p = len(THOUGHT_LEVELS) - 1
    assert torch.allclose(a[p][:, :, :11], b[p][:, :, :11], atol=1e-4)
    assert not torch.allclose(a[p][:, :, 11:], b[p][:, :, 11:], atol=1e-4)
    assert torch.allclose(a[p], c[p], atol=1e-4)


def test_membrane_step_gradients():
    """The fused membrane step and current give the gradients autograd gives the plain formula."""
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


@cuda
def test_memory_pieces_seen_only_after_their_thought(plan):
    """A group sees the pieces of the thoughts before it, never those of its own or later ones."""
    torch.manual_seed(0)
    codec = Codec(16384).cuda().eval()
    cfg = MindConfig(thoughts=4, hops=2, pattern_hops=(), checkpoint=False, embodied=False, ephaptic=False)
    mind = ConnectomeMind(plan, 16384, codec.latent, codec.codes, cfg).cuda().eval()
    tokens = torch.randint(1, 16384, (1, 4, LENGTH), device="cuda")
    ids, total = codec.codes_of(tokens.view(-1, LENGTH))
    ids = [i.view(1, 4, -1) for i in ids]
    total = total.view(1, 4, LENGTH, -1)
    so_far = [r.view(1, 3, LENGTH, -1) for r in codec.running([i[:, 1:].reshape(3, -1) for i in ids])]
    when = torch.arange(1, 4, device="cuda")
    with torch.no_grad():
        a, _ = mind(total[:, :3], tokens[:, :3], so_far, when, spoken=tokens[:, 1:], memory_pieces=tokens[:, :3])
        changed = tokens[:, :3].clone()
        changed[:, 2] = torch.randint(1, 16384, (1, LENGTH), device="cuda")
        b, _ = mind(total[:, :3], tokens[:, :3], so_far, when, spoken=tokens[:, 1:], memory_pieces=changed)
    p = len(THOUGHT_LEVELS) - 1
    # the third remembered thought is seen by the third group alone
    assert torch.allclose(a[p][:, :2], b[p][:, :2], atol=1e-4)
    assert not torch.allclose(a[p][:, 2], b[p][:, 2], atol=1e-4)
