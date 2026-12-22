"""Numerical exactness & gradient verification for Blackwell/RTX 5070 fused kernels."""
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ec import kernels
from ec.connectome import Synapses, _Hop
from ec.optim import enable_blackwell_fp8, make_optimizer
from ec.pattern import MushroomBody, PatternSynapses
from ec.plan import BRAIN, Plan

PLAN = ROOT / "data" / "plan" / "plan.rvmp"
CONNECTOME = ROOT / "data" / "plan" / "fly_connectome.rvcn"
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")


@pytest.fixture(scope="module")
def plan():
    return Plan(PLAN, CONNECTOME)


@cuda
def test_fused_dale_conductances_exact_fwd_and_bwd(plan):
    torch.manual_seed(42)
    syn = Synapses(plan, False).cuda()
    with torch.no_grad():
        syn.raw.normal_(0.0, 0.3)

    x_ref = torch.rand(12, plan.size[BRAIN], device="cuda", dtype=torch.float32, requires_grad=True)
    x_opt = x_ref.detach().clone().requires_grad_(True)
    v_ref = syn.values().detach().clone().requires_grad_(True)
    v_opt = syn.values().detach().clone().requires_grad_(True)

    ge_ref = kernels.synapses(x_ref, F.relu(v_ref), syn.rowptr, syn.cols, syn.t_rowptr, syn.t_cols, syn.t_order, syn.rows, syn.shape[0])
    gi_ref = kernels.synapses(x_ref, F.relu(-v_ref), syn.rowptr, syn.cols, syn.t_rowptr, syn.t_cols, syn.t_order, syn.rows, syn.shape[0])
    ge_opt, gi_opt = kernels.synapses_ei(
        x_opt, v_opt, syn.rowptr, syn.cols, syn.t_rowptr, syn.t_cols, syn.t_order, syn.rows, syn.shape[0]
    )
    assert torch.allclose(ge_opt, ge_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(gi_opt, gi_ref, atol=1e-4, rtol=1e-4)

    w_e = torch.randn_like(ge_ref)
    w_i = torch.randn_like(gi_ref)
    ((ge_ref * w_e).sum() + (gi_ref * w_i).sum()).backward()
    ((ge_opt * w_e).sum() + (gi_opt * w_i).sum()).backward()

    assert torch.allclose(x_opt.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(v_opt.grad, v_ref.grad, atol=1e-4, rtol=1e-4)


@cuda
def test_sparse_mushroom_body_exact_fwd_and_bwd(plan):
    torch.manual_seed(7)
    mb_dense = MushroomBody(plan, PatternSynapses(density=1.0, claws=6, winners=0.05, compartments=64)).cuda()
    mb_sparse = MushroomBody(plan, PatternSynapses(density=1.0, claws=6, winners=0.05, compartments=64)).cuda()
    mb_sparse.load_state_dict(mb_dense.state_dict(), strict=True)

    near_d = torch.randn(2, 6, plan.size[BRAIN], device="cuda", dtype=torch.float32, requires_grad=True)
    near_s = near_d.detach().clone().requires_grad_(True)

    # Dense reference: explicit fire() @ kc_to_mbon
    fired_d = mb_dense.fire(near_d, held=0.75)
    comp_d = fired_d @ mb_dense.kc_to_mbon
    gate_d = 1.0 + torch.tanh(mb_dense.dan_gate(near_d[..., mb_dense.dan]))
    out_d = mb_dense.mbon_to_out(F.silu(comp_d * gate_d))

    # Sparse Triton path through forward()
    cur_s = mb_sparse(near_s, {"held": 0.75})
    out_s = cur_s[..., mb_sparse.outputs]

    assert torch.allclose(out_s, out_d, atol=2e-3, rtol=2e-3)

    g_out = torch.randn_like(out_d)
    (out_d * g_out).sum().backward()
    (out_s * g_out).sum().backward()

    assert torch.allclose(near_s.grad, near_d.grad, atol=5e-3, rtol=5e-3)
    assert torch.allclose(mb_sparse.kc_to_mbon.grad, mb_dense.kc_to_mbon.grad, atol=5e-3, rtol=5e-3)
    assert torch.allclose(mb_sparse.kc_bias.grad, mb_dense.kc_bias.grad, atol=5e-3, rtol=5e-3)
    assert torch.allclose(mb_sparse.claw_raw.grad, mb_dense.claw_raw.grad, atol=5e-3, rtol=5e-3)


@cuda
def test_blackwell_optimizers_and_fp8():
    torch.manual_seed(0)
    for kind in ("adamw", "adamw8bit", "adamw4bit", "muon"):
        m = torch.nn.Sequential(
            torch.nn.Linear(256, 512, bias=False),
            torch.nn.SiLU(),
            torch.nn.Linear(512, 256, bias=False),
        ).cuda()
        opt = make_optimizer(m, kind=kind, lr=1e-3)
        x = torch.randn(32, 256, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = m(x).pow(2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        assert torch.isfinite(loss)

    m_fp8 = torch.nn.Sequential(
        torch.nn.Linear(256, 512, bias=False),
        torch.nn.SiLU(),
        torch.nn.Linear(512, 256, bias=False),
    ).cuda()
    n = enable_blackwell_fp8(m_fp8)
    assert n == 2
    x = torch.randn(32, 256, device="cuda", dtype=torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = m_fp8(x)
    y.pow(2).mean().backward()
    assert torch.isfinite(y).all()


@cuda
def test_chess_connectome_and_batched_mcts(plan):
    import chess
    from ec.chess_connectome import ChessConnectome, ChessMindConfig, encode_board
    from ec.train_chess import BatchedConnectomeSearcher

    torch.manual_seed(0)
    cfg = ChessMindConfig(
        hops=2, rank=64, cortical_rank=64, d_attn=128, heads=4, entry=128, read=128,
        pattern_hops=(1,), pattern=PatternSynapses(density=4.0, claws=6, compartments=32),
    )
    model = ChessConnectome(plan, cfg).cuda()
    b = chess.Board()
    x = torch.from_numpy(encode_board(b))[None].cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(x)
    assert out["policy_logits"].shape == (1, 4096)
    assert out["q_logits"].shape == (1, 4096)
    assert out["wdl_logits"].shape == (1, 3)
    assert out["daring_logits"].shape == (1, 4096)
    (out["policy_logits"].sum() + out["q_logits"].sum() + out["wdl_logits"].sum() + out["daring_logits"].sum()).backward()
    assert model.hops[0].within.raw.grad is not None and torch.isfinite(model.hops[0].within.raw.grad).all()

    searcher = BatchedConnectomeSearcher(model, batch_size=4)
    move, val, evals = searcher.search(b, sims=8)
    assert move in b.legal_moves and evals >= 1

