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
    cfg = MindConfig(thoughts=4, hops=2, pattern_hops=(1,), pattern=PatternSynapses(density=0.5), checkpoint=False)
    mind = ConnectomeMind(plan, 16384, codec.latent, codec.codes, cfg).cuda().eval()
    b = 1
    tokens = torch.randint(1, 16384, (b, 4, LENGTH), device="cuda")
    ids, total = codec.codes_of(tokens.view(-1, LENGTH))
    ids = [i.view(b, 4, -1) for i in ids]
    total = total.view(b, 4, LENGTH, -1)
    running = codec.running([i[:, 1:].reshape(b * 3, -1) for i in ids])
    so_far = [r.view(b, 3, LENGTH, -1) for r in running]
    when = torch.arange(1, 4, device="cuda")
    with torch.no_grad():
        outs, val = mind(total[:, :3], tokens[:, :3], so_far, when)
        kept = mind.remember(total[:, :3])
        for level in range(len(THOUGHT_LEVELS)):
            o, v = mind.think(kept, tokens[:, 2], [so_far[level][:, 2]], [level])
            assert torch.allclose(o[0], outs[level][:, 2], atol=2e-2, rtol=2e-2), level
        assert torch.allclose(v, val[:, 2], atol=2e-2)


@cuda
def test_language_share_drops_connections(plan):
    torch.manual_seed(0)
    cfg = MindConfig(thoughts=3, hops=1, pattern_hops=(), checkpoint=False)
    mind = ConnectomeMind(plan, 16384, 64, 1024, cfg).cuda().eval()
    syn = mind.hops[0].within
    assert syn.held(128) < syn.held(256)
    assert syn.held(256) == syn.connections
