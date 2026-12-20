"""Wall-clock inference speed benchmark: 8-step parallel NCM vs 24-step autoregressive decoding.

    python -m ec.bench.speed --mind ec_human_v3_ncm --transformer tf_hours
"""
import argparse
import json
import time

import torch

from ..codec import LENGTH
from ..connectome import share_threshold
from ..run import ROOT, fixed_windows, gpu_free
from .generate import Imagining
from .run import RESULTS, load_mind, load_transformer
from .score import OurTokens


@torch.no_grad()
def ar_thought_connectome(mind, context_tokens, steps=LENGTH, language=1.0, held=1.0):
    """Generate `steps` (24) tokens autoregressively with per-hop KV caching on ConnectomeMind."""
    b, prefix_len = context_tokens.shape
    dev = context_tokens.device
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, kv_cache = mind.forward_tokens(context_tokens, language=language, held=held, return_kvs=True, noisy=False)
    tok = logits[:, -1].argmax(-1, keepdim=True)
    out = [tok]
    cos_t, sin_t = mind._rot(prefix_len + steps + 2, dev)
    thresh = share_threshold(language)
    for t in range(steps - 1):
        pos = prefix_len + t
        cos, sin = cos_t[pos:pos + 1], sin_t[pos:pos + 1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = mind._enter_brain(mind.word(tok))
            x, new_kvs = mind._run_hops(
                x, cos, sin, attn_mask=None, is_causal=False, threshold=thresh,
                held=held, kv_prefixes=kv_cache, return_kvs=True, noisy=False,
            )
            h = mind.read_norm(mind.read(mind.final_rates(x)))
            nxt = mind.to_pieces(h)[:, -1].argmax(-1, keepdim=True)
            kv_cache = [(torch.cat([k0, k1], dim=2), torch.cat([v0, v1], dim=2))
                        for (k0, v0), (k1, v1) in zip(kv_cache, new_kvs)]
        out.append(nxt)
        tok = nxt
    return torch.cat(out, dim=1)


@torch.no_grad()
def ncm_thought_no_judge(imag, context_tokens, k=1):
    """Generate 24 tokens in 8 parallel coarse-to-fine NCM steps + 1 codec decode (no rationale overhead)."""
    prefix_len = context_tokens.shape[1]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ctx_kvs = imag.mind.remember(context_tokens, imag.language, imag.held)
    kv_cache = [(kk.expand(k, -1, -1, -1), vv.expand(k, -1, -1, -1)) for kk, vv in ctx_kvs]
    total = None
    for level in range(len(imag.codec.levels)):
        so_far = torch.zeros(k, LENGTH, imag.codec.latent, device=imag.device) if total is None else total
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, kv_cache = imag.mind.think_level(
                kv_cache, prefix_len, level, so_far, imag.language, imag.held,
            )
        code = logits.argmax(-1)
        up = imag.codec._refine_level(level, imag.codec.book[level][code].float())
        total = up if total is None else total + up
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pieces = imag.codec.decode(total).argmax(-1)
    return pieces


@torch.no_grad()
def ar_thought_transformer(model, context_tokens, steps=LENGTH):
    """Generate `steps` (24) tokens autoregressively on the Transformer baseline."""
    ids = context_tokens.clone()
    for _ in range(steps):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            nxt = model(ids)[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
    return ids[:, -steps:]


def bench_fn(fn, warmup=3, trials=12):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(trials):
        fn()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / trials
    return {"ms_per_thought": round(dt * 1000.0, 2), "tokens_per_sec": round(LENGTH / dt, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mind", required=True)
    ap.add_argument("--transformer", default="tf_hours")
    ap.add_argument("--context-thoughts", type=int, default=8)
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    free, pids = gpu_free()
    if not free:
        raise SystemExit(f"another process is computing on the GPU ({pids})")
    RESULTS.mkdir(exist_ok=True)
    ours = OurTokens()
    ctx = fixed_windows("val", a.context_thoughts * LENGTH, 1, seed=99).cuda()
    res = {"mind": a.mind, "context_tokens": int(ctx.shape[1]), "thought_tokens": LENGTH}

    mind, codec, _, _ = load_mind(a.mind)
    imag = Imagining(mind, codec, ours.end)
    res["connectome_ncm_8step"] = bench_fn(lambda: ncm_thought_no_judge(imag, ctx, k=1), trials=a.trials)
    res["connectome_ncm_8step_with_rationale"] = bench_fn(lambda: imag.thought_ncm(ctx, k=1, temperature=0.0), trials=a.trials)
    res["connectome_ar_24step_kv"] = bench_fn(lambda: ar_thought_connectome(mind, ctx, steps=LENGTH), trials=a.trials)
    res["ncm_vs_ar_speedup"] = round(
        res["connectome_ar_24step_kv"]["ms_per_thought"] / res["connectome_ncm_8step"]["ms_per_thought"], 3
    )
    del mind, codec, imag
    torch.cuda.empty_cache()

    if a.transformer:
        model, _ = load_transformer(a.transformer)
        res["transformer"] = a.transformer
        res["transformer_ar_24step"] = bench_fn(lambda: ar_thought_transformer(model, ctx, steps=LENGTH), trials=a.trials)
        del model
        torch.cuda.empty_cache()

    out_path = RESULTS / (a.out or f"speed_{a.mind}.json")
    out_path.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
