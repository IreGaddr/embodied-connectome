# Embodied Connectome against a traditional LLM

| Model | Params | Pieces taught | GPU h | kWh | Bits/byte | Pattern | Discrimination | Reasoning |
|---|---|---|---|---|---|---|---|---|
| Human-Scaled Embodied Connectome v3 + NCM Polish (129 M tok, matched to TF) | 308 M | 15 M | 3.6 | 0.49 | 1.279 | 57.0 % | 73.2 % | 37.4 % |
| Human-Scaled Embodied Connectome v3 (114 M tok, 1.45 kg human 3D + Ragnavoxel) | 308 M | 114 M | 19.5 | 2.73 | 1.291 | 58.4 % | 72.3 % | 37.4 % |
| Embodied Connectome, living and embodied (old setup) | 270 M | 43 M | 14.9 | 2.20 | 1.725 | 23.7 % | 54.7 % | 32.2 % |
| Embodied Connectome before its cells lived (old static hops) | 225 M | 101 M | 14.7 | 2.12 | 3.317 | 22.9 % | 41.3 % | 31.6 % |
| Transformer 219 M, same GPU hours as the Connectome | 219 M | 133 M | 1.3 | 0.19 | 1.242 | 60.1 % | 76.4 % | 38.3 % |
| SmolLM2-135M (open, 2 T pieces) | 135 M | 0 M | nan | nan | 0.904 | 84.9 % | 87.5 % | 52.6 % |
| SmolLM2-360M (open, 4 T pieces) | 362 M | 0 M | nan | nan | 0.835 | 89.8 % | 88.9 % | 59.8 % |

## What each part of the living mind adds (20 M pieces each)

| Mind | Bits/byte | Pattern | Discrimination | Reasoning | GPU h |
|---|---|---|---|---|---|
| Full Human Embodied Connectome (15 M: living + human 3D + ephaptic + body) | 1.622 | 28.1 % | 60.0 % | 33.0 % | 2.6 |
| - Ragnavoxel Body (15 M: living + human 3D + ephaptic, text-only) | 1.536 | 36.0 % | 62.3 % | 34.7 % | 2.3 |
| - 3D Human Ephaptic Field (15 M: living + human 3D, no field/body) | 1.553 | 27.7 % | 62.2 % | 33.9 % | 2.2 |
| - Human Geometry & Cortical Expansion (15 M: raw 1x fly geometry, no body) | 1.556 | 30.9 % | 62.8 % | 33.5 % | 2.0 |
| - Living Conductance Membranes (15 M: static RMSNorm+GELU hops, human cortex) | 1.451 | 56.5 % | 67.4 % | 35.6 % | 1.5 |
| Pure Transformer 219 M (15 M matched tokens) | 1.554 | 27.9 % | 62.9 % | 33.6 % | 0.2 |

## Living in Ragnavoxel (lessons it never saw)

| Run | Thought nats/piece | Says it right | Muscle effort error | Brain motor error |
|---|---|---|---|---|
| ec_human_v3_ncm | 0.654 | 99.2 % | 0.0015 | 0.0936 |
| ec_human_v3 | 0.697 | 99.2 % | 0.0017 | 0.0885 |
| ec_human_full | 2.125 | 97.7 % | 0.0044 | 0.1361 |
| abl_full_15m | 1.238 | 99.2 % | 0.0021 | 0.1048 |
| ec_live | 0.002 | 99.6 % | 0.0015 | 0.0922 |
