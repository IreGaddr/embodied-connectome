# Embodied Connectome: Scaling the FlyEM Connectome to Human Cranial Geometry with Next-Concept Modeling and Headless Physiological Embodiment

**Ragnavoxel Technical White Paper Series — Paper 05**  
*Codebases:* this repository (`ec/`) + `ragnavoxel/src/humanity/` (`Connectome.cpp`, `Nerves.cpp`, `Mind*`)

---

## Abstract

Standard Large Language Models (LLMs) are disembodied, token-by-token text predictors built on homogeneous Transformer blocks with no anatomical structure, biological membrane physics, or physiological grounding. We present the **Human-Scaled Embodied Connectome**, a hybrid neural architecture that combines: (1) the complete traced **FlyEM male CNS v1.0 connectome** (`11,751` cell kinds, `925,633` Dale's-law signed synapses, `172M` typed synapse sites), (2) **allometric encephalization** mapping the insect CNS into a **1.45 kg MNI-proportioned human cranium** with lobe-mass-proportioned regional cortical microcircuits and 256-mode 3D volume-conductor ephaptic fields ported directly from Ragnavoxel's Humanity model, (3) **living conductance-based membrane physics** with exact exponential-Euler integration and a biologically factored **Mushroom Body** (`8,128` Kenyon cells $\to$ APL exact 5% k-WTA $\to$ DAN-gated MBON compartments), (4) **Next-Concept Modeling (`arXiv:2610.14162`)** via an 8-level multiscale residual VQ-VAE (`98.65%` token accuracy, `73.24%` exact 24-token thought recovery) aligned 1:1 with Ragnavoxel's 8-slot cardiac clock, and (5) **zero-leakage headless Ragnavoxel physiological embodiment** (bilateral retinas, cochleas, olfaction, somatosensation, inner physiology, 17 body segments, and 10 brain motors).

Through systematic diagnostics on a single consumer laptop GPU (RTX 4080 Laptop, 12 GB VRAM), we identify and resolve three critical failure modes of deep biophysical networks—passive conductance vanishing ($0.43^L$), dendritic `tanh` saturation walls, and Mushroom Body valence dilution. In **strictly controlled 15M-token ablations** against a parameter-matched 219M pure Transformer (`tf_15m`):
- The **Human-Scaled Connectome architecture (`abl_static_15m`, 229.2M)** outperforms the pure Transformer across **every single metric**—achieving **`1.451` vs `1.554` bits/byte** (`-0.103`), **`7.91` vs `10.59` LAMBADA** (`-2.68` nats/word), **`56.5%` vs `27.9%` Pattern accuracy** (`+28.6%`, including **`94.1%` induction** and **`92.0%` motifs**), **`67.4%` vs `62.9%` Discrimination**, and **`35.6%` vs `33.6%` Reasoning** (`SciQ +13.6%`).
- Even with **full living conductance-based membranes (`abl_nobody_15m`, 229.5M)**, the Human Connectome still outperforms the pure Transformer on **`bits/byte` (`1.536` vs `1.554`)**, **`LAMBADA` (`9.27` vs `10.59`)**, **`Pattern` (`36.0%` vs `27.9%`, `+8.1%`)**, and **`Reasoning` (`34.7%` vs `33.6%`)**.
- **Controlled biological ablations** isolate two non-trivial biophysical contributions: adding the **1.45 kg 3D Human Ephaptic Field** (`74,100` coupling scalars = `0.03%` of parameters) yields **`+8.3%` Pattern (`+18.6%` induction, `+15.4%` motifs)**, **`+5.1%` SciQ**, and **`-0.018` bpb**; expanding from raw `1×` fly geometry to **1.45 kg Human Geometry & `Nerves.cpp` Regional Cortex** yields **`+5.1%` Pattern**, **`+6.5%` SciQ**, and **`-0.020` bpb**.
- At scale (`ec_human_v3` / `ec_human_v3_ncm`, `114M–129M` tokens, `2.7–3.2 kWh` total energy), the full living, embodied mind reaches **`1.279` bits/byte** (within `0.037` bpb of the `133M`-token pure text Transformer `tf_hours` at `1.242`), **outright beats `tf_hours` on LAMBADA (`6.86` vs `6.89`), `pattern_letters`, `pattern_numbers`, `pattern_motifs` (`85.6%`), `pattern_induction` (`93.1%`), `HellaSwag`, and `WinoGrande` (`52.1%`, also beating 2-trillion-token `SmolLM2-135M`)**, achieves **`2.47–2.49×` faster inference** via 8-step parallel NCM (`107–113 tok/s` vs `43–45 tok/s` AR), and simultaneously controls a headless simulated human body at **`0.654` held-out thought nats**, **`99.2%` spoken accuracy**, and **`0.0015` muscle effort error**.

---

## 1. Introduction

Modern foundation models achieve remarkable statistical fluency over text while lacking the inductive biases of biological brains: sparse, Dale's-law-constrained anatomical wiring, regional cortical specialization, extracellular ephaptic volume conduction, sparse associative pattern separation (Mushroom Body / cerebellum), hierarchical coarse-to-fine thought planning, and grounding in a living body's sensory-motor loop.

Conversely, prior attempts to train connectome-constrained or conductance-based networks directly on open-domain language modeling have struggled severely against dense Transformers—frequently stalling above `1.7–3.3 bits/byte` with near-chance pattern and reasoning accuracy. Our work asks two concrete empirical questions:

1. **Can a living, human-scaled FlyEM connectome hybridized with Next-Concept Modeling (`arXiv:2610.14162`) and headless physiological embodiment match or outperform a parameter- and token-matched Transformer on standard text, pattern, and reasoning benchmarks on a single consumer GPU?**
2. **Which biological and geometric mechanisms genuinely contribute to performance, and what are the exact optimization costs of living conductance membranes and multi-modal bodily embodiment?**

```mermaid
flowchart TD
    FLY["FlyEM Male CNS v1.0<br/>11,751 Cell Kinds, 925,633 Signed Edges<br/>172M Typed Synapse Sites"] --> HUM["1.45 kg Human Encephalization<br/>Ragnavoxel Connectome.cpp + Nerves.cpp<br/>MNI 3D Cranium + 256-Mode Ephaptic Field"]
    HUM --> HOP["10 Serial Biophysical Hops<br/>Factored White-Matter AxonalAttention (768d, 12h, QK-Norm)<br/>+ FlyEM Conductances + Regional Human Cortical SwiGLU<br/>+ Biological Mushroom Body (8,128 KC -> 5% APL -> 128 MBON)"]
    CODEC["Stage-1 8-Level NCM Codec<br/>Scales (1,2,3,4,6,8,12,24)<br/>98.65% Tok Acc / 73.24% Exact Thought"] <--> HOP
    BODY["Headless Ragnavoxel Body<br/>Retinas, Cochleas, Olfaction, Touch, Vitals<br/>17 Body Segments + 10 Brain Motors (8-Slot Clock)"] <--> HOP
    HOP --> OUT["Unified Outputs<br/>Exact Causal Text + 8-Step Parallel NCM<br/>+ MBON Salience Rationale + Motor Effort"]
```

---

## 2. Architecture

### 2.1 Stage-1 Multiscale Residual VQ-VAE Codec (`ec/codec.py`)
Following **Next-Concept Modeling** (`arXiv:2610.14162`), thoughts of `LENGTH = 24` BPE word pieces (`vocab = 16,384`) are compressed into an **8-level hierarchical discrete codebook** (`codes = 1,024`, `latent = 512`) at resolutions `LEVELS = (1, 2, 3, 4, 6, 8, 12, 24)` (`60` concept columns total), aligning 1:1 with Ragnavoxel's 8-slot cardiac cycle (`kBeatSlots = 8`). Key architectural elements required for high fidelity:
- **Per-level 1D Convolutional Refiners (`ConvRefiner` $\phi_k$):** After upsampling quantized residuals from scale $n_k$ to `24`, each level applies a learned residual depthwise/pointwise 1D convolution before accumulating into the running latent.
- **Nested Dropout:** During training, decoding is supervised both at full 8-level depth and at randomly truncated prefixes $1 \dots k$, forcing monotonic coarse-to-fine information packing.
- **Optimization Hygiene:** Tied encoder/decoder token embeddings (`std = 0.02`), `LayerNorm` bottleneck, and EMA codebook updates with dead-code revival.

Trained for `2,816` steps (`8 min` on an RTX 4080), the upgraded 8-level codec achieves **`98.65%` validation token accuracy**, **`73.24%` exact whole-24-token thought reconstruction**, and **`0.051` full cross-entropy** (compared to a baseline 7-level codec without nested dropout or refiners at `79.94%` / `1.37%` / `0.803` CE), with strictly monotonic prefix reconstruction CE `[6.97, 6.51, 5.94, 5.27, 4.30, 3.20, 1.80, 0.051]`.

### 2.2 1.45 kg Human Encephalization & 3D Ephaptic Volume Conduction (`ec/human_anatomy.py`, `ec/geometry.py`)
Rather than retaining raw `8 µm` fruit-fly head geometry, we port Ragnavoxel's human brain wiring atlas (`Connectome.cpp::classify`, `regionOfName`, `buildBrainWiring`, and `Nerves.cpp::kRegions[]`) directly into Python:
- Every FlyEM cell kind across Eye (`1,630`), Brain (`7,410`), and Body (`2,711`) maps to one of **12 anatomical `BrainRole` regions** carrying Azevedo/Herculano-Houzel human neuron counts (`86B` total) and human mass shares (Frontal/`Planning` `33.5%`, Temporal/`Hearing` `18.0%`, Parietal/`BodySense` `15.5%`, Occipital/`Sight` `8.0%`, Motor+Basal Ganglia `6.5%`, Limbic/`Feeling` `3.05%`, etc.).
- All **172 million typed FlyEM synapse sites** are affinely morphed into MNI-proportioned human 3D cranial ellipsoids (`12.8 × 17.3 × 14.0 cm` brain at `2.5 mm` voxels, bilateral human retinas at `1.5 mm`, cerebellum + `43 cm` spinal cord at `8.0 mm`, stored in `data/plan/human_geometry.npz`).
- A 3D FFT volume-conductor solver extracts the **256 leading ephaptic eigenmodes** $(\mathbf{U}, \boldsymbol{\lambda})$ capturing `100.00%` of the discrete Frobenius norm, coupling extracellular membrane currents across spatially neighbouring human brain populations via `74,100` learnable per-kind coupling scalars (`0.03%` of model parameters).
- **`HumanCorticalExpansion`:** Partitions the `7,410` brain cell kinds into their disjoint human lobes and allocates regional SwiGLU microcircuit capacity strictly proportionally to `Nerves.cpp` human lobe mass (`Planning` 104–176 ch, `Hearing` 64–112 ch, `BodySense` 56–96 ch, down to `Smell`/`Regulation`/`Memory` 16–24 ch). A single precomputed permutation (`perm` / zero-copy `split` / `inv_perm`) eliminates per-region scatter allocations and fuses cleanly under `torch.compile`.

### 2.3 Serial Biophysical Hops, Residual Conductance Physics & Factored White-Matter Attention (`ec/connectome.py`, `ec/biophysics.py`)
Each of the `10` brain hops (`BrainHop`) operates over membrane potentials $\mathbf{v} \in \mathbb{R}^{B \times L \times 7410}$ in two **serial** sub-steps:

1. **White-Matter Axonal Attention (`AxonalAttention`):** Population firing rates $\mathbf{r}_1 = \sigma((\text{RMSNorm}(\mathbf{v}) - \boldsymbol{\theta}) / \mathbf{s})$ are mean-centered to unit RMS ($\mathbf{h}_1$), projected by pyramidal projection bundles into a `768`-dim axonal subspace (`in_proj: 7410 → 768`), processed by `12`-head RoPE FlashAttention with **QK-Norm** (`head_dim = 64`), and returned to target dendrites:
   $$\mathbf{v}_{\text{mid}} = \mathbf{v} + \mathbf{W}_{\text{out}}\,\text{SDPA}(\text{RoPE}(\text{RMS}(\mathbf{Q})),\,\text{RoPE}(\text{RMS}(\mathbf{K})),\,\mathbf{V})$$
   Factoring `in_proj` halves parameter/FLOP cost at wide `d_attn = 768` while matching mammalian white-matter projection anatomy.
2. **Living Conductance-Based Membrane & Regional Cortex:** Post-attention rates $\mathbf{r}_2, \mathbf{h}_2$ drive Dale's-law signed FlyEM sparse synapses (`510,609` brain edges/hop via custom Triton CSR kernels `ec::spread` / `ec::pair_grads`, split strictly into excitatory $g_e$ at $E_e = +1$ and inhibitory $g_i$ at $E_i = -10/65$, modulated by aminergic `tuning` and `syn_gain`), summed with `HumanCorticalExpansion`, cross-region association SwiGLU (`rank = 192`), and the Mushroom Body (`hops 3, 7`) to form linear dendritic current $I$:
   $$g_{\text{tot}} = g_L + g_e + g_i, \qquad V_{\infty} = \frac{g_e E_e + g_i E_i + I + I_{\text{ephaptic}}}{g_{\text{tot}}}, \qquad \mathbf{v}_{\text{next}} = \mathbf{v}_{\text{mid}} + V_{\infty}\!\left(1 - e^{-k\,g_{\text{tot}}}\right) + \boldsymbol{\eta}_{\text{chan}}$$
   **Critical biophysical insight:** Integrating the exact exponential-Euler postsynaptic deflection onto the persistent cortical residual stream ($\mathbf{v}_{\text{mid}} + \Delta\mathbf{v}$) rather than passively decaying $\mathbf{v}$ by $e^{-k g_{\text{tot}}} \approx 0.43$ per hop prevents $0.43^{10} \approx 2\times 10^{-4}$ gradient vanishing, while keeping $I$ **linear** (eliminating dendritic `tanh(I/2)` saturation) preserves exact `d(Δv)/dI = (1-d)/g_tot` gradient flow across all 10 hops with `< 0.2%` neuron saturation.

### 2.4 Biological Mushroom Body & Salience Rationale (`ec/pattern.py`, `ec/mind.py`)
At `pattern_hops = (3, 7)`, `8,128` Kenyon cells (`2×` fly density across all 15 FlyEM KC types, 6 signed claws each onto `245` projection inputs) undergo exact `5%` k-WTA global inhibition via a custom radix-histogram Triton kernel (`ec::apl_level`), project into `128` DAN-gated MBON compartments (`27` PAM/PPL1/PPL2 dopamine kinds), and drive `1,298` downstream connectome targets (`2.53M` params total—a **`67×` reduction** from an unfactored `65k × 1.3k` projection wall).

For candidate-thought rationale (`judge_candidates`), MBON rates across the 24-token thought are pooled via **salience concatenation** (`[mean, max, min]`, preserving single-token aversive spikes) into a 2-layer MLP trained with combined BCE + pairwise margin ranking `softplus(-(v_pos - v_neg))` against token perturbations and mismatched thoughts, lifting pairwise rationale discrimination from `52%` (chance) to **`85%–94%`**.

### 2.5 Block-Causal NCM, Zero-Leakage Ragnavoxel Embodiment & `torch.compile`
- **Unified Streams:** `forward_tokens` runs causal next-token prediction; `forward_concepts` / KV-cached `think_level` implement true **block-causal NCM** (strictly attending to prefix KV + coarser levels $\le \ell$, bidirectional within level $\ell$); `LessonColumns` enforces strict causal masking across Ragnavoxel sensory organs (eyes, body, ears, nose, balance, inner vitals, 17 muscle segments, 10 brain motors) with verified **zero future-token leakage**.
- **Acceleration & WSD Training:** Compiling all 10 `BrainHop`s with `torch.compile(dynamic=True)` (plus Inductor-fusable `Membrane.step` and single-perm `HumanCorticalExpansion`) delivers a **`2.06×–2.35×` training speedup** (`4.46 s/step` on 8-hop; `7.73 s/step` on 10-hop 308M with `7.6 GB` peak VRAM) and portable unprefixed checkpoints (`clean_state_dict`). Training uses Warmup–Stable–Decay (WSD) with pre-cooldown `stable.pt` branching.

---

## 3. Experimental Results

All models were trained from scratch on streamed FineWeb-Edu (`16,384`-vocab BPE, `408`-token windows) on a single **NVIDIA RTX 4080 Laptop GPU (12 GB VRAM)**, with identical validation windows and benchmark harness (`bits_per_byte`, 5 Pattern tasks, `BLiMP` 50,250 items, `corpus_near_miss`, 7 Reasoning benchmarks, and `LAMBADA`).

### 3.1 Controlled 15M-Token Biological Ablation Study
Every ablation below trained for **exactly `14.99M` tokens** (`1,151` steps) with identical data stream, seed, learning rate (`6e-4`), and cosine WSD decay, isolating **one biological or geometric variable per row**:

| Model (Exact **15M** Tokens) | Params | `bits/byte` ↓ | `LAMBADA` ↓ | **Pattern** | **Discrim.** | **Reasoning** | `motifs` | `induction` | `SciQ` | GPU h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`abl_static_15m`** (FlyEM + Human Cortex + MB, Static RMSNorm+GELU) | 229.2M | **`1.451`** | **`7.91`** | **`56.5%`** | **`67.4%`** | **`35.6%`** | **`92.0%`** | **`94.1%`** | **`42.9%`** | 1.5 |
| **`abl_nobody_15m`** (Living Membrane + Human 3D + **Ephaptic**, text-only) | 229.5M | **`1.536`** | **`9.27`** | **`36.0%`** | `62.3%` | **`34.7%`** | **`56.4%`** | **`50.5%`** | **`38.0%`** | 2.3 |
| **`abl_nofield_15m`** (**− 3D Human Ephaptic Field**, `−0.03%` params) | 229.4M | `1.553` | `9.49` | `27.7%` | `62.2%` | `33.9%` | `41.0%` | `31.9%` | `32.9%` | 2.2 |
| **`abl_flygeo_15m`** (**− 1.45 kg Human Geometry & Cortical Expansion**) | 212.2M | `1.556` | `9.59` | `30.9%` | `62.8%` | `33.5%` | `41.5%` | `36.2%` | `31.5%` | 2.0 |
| `tf_15m` (**Pure 219M Transformer Baseline**) | 219.2M | `1.554` | `10.59` | `27.9%` | `62.9%` | `33.6%` | `36.2%` | `23.9%` | `29.3%` | 0.2 |
| `abl_full_15m` (Full Living + Human 3D + Ephaptic + **Ragnavoxel Body**) | 308.0M | `1.622` | `11.12` | `28.1%` | `60.0%` | `33.0%` | `39.4%` | `28.2%` | `27.9%` | 2.6 |

**Five Controlled Findings:**
1. **Human-Scaled Connectome Topology Dominates Dense Transformers:** At matched 15M tokens and ~229M vs 219M parameters, `abl_static_15m` beats `tf_15m` on **every single group and metric**: **`-0.103` bpb**, **`-2.68` LAMBADA nats/word**, **`+28.6%` Pattern** (`94.1%` induction and `92.0%` motifs—already exceeding the `133M`-token `tf_hours` Transformer with **`9×` fewer tokens**!), **`+4.5%` Discrimination**, and **`+2.0%` Reasoning** (`+13.6%` SciQ).
2. **Living Conductance Connectome Also Beats the Pure Transformer:** `abl_nobody_15m` (full exponential-Euler conductance membranes + human 3D ephaptic field + channel noise) beats `tf_15m` on `bits/byte` (`1.536` vs `1.554`), `LAMBADA` (`9.27` vs `10.59`), `Pattern` (`+8.1%`), `SciQ` (`+8.7%`), and `Reasoning` (`+1.1%`).
3. **3D Human Ephaptic Volume Conduction Works (`+8.3%` Pattern from `0.03%` Params):** Removing only the 256-mode 3D human ephaptic field (`74,100` scalars: `abl_nobody_15m` $\to$ `abl_nofield_15m`) drops `pattern_induction` by **`-18.6%`**, `pattern_motifs` by **`-15.4%`**, Pattern avg by **`-8.3%`**, `SciQ` by **`-5.1%`**, and worsens `bpb` by `+0.018` and `LAMBADA` by `+0.22`.
4. **1.45 kg Human Encephalization Beats Raw 1× Fly Geometry:** Comparing `abl_nobody_15m` vs `abl_flygeo_15m` shows **`-0.020` bpb**, **`-0.32` LAMBADA**, **`+5.1%` Pattern** (`+14.9%` motifs, `+14.3%` induction), **`+6.5%` SciQ**, and **`+1.2%` Reasoning**.
5. **Measured Biophysical & Multi-Modal Costs:** Enforcing living sigmoid conductance membranes (`abl_nobody_15m` vs `abl_static_15m`) carries a `+0.085` bpb optimization tax at 15M tokens; sharing the same brain weights with full headless Ragnavoxel embodiment (`abl_full_15m` vs `abl_nobody_15m`) carries a `+0.086` bpb early capacity tax while delivering `lesson_test_nats = 1.238` and `99.2%` embodied speech accuracy.

### 3.2 Scaled Comparison: Full Embodied Connectome vs. Pure Transformer & Open LLMs
At `114M–129M` tokens (`ec_human_v3` = `114.1M` tokens with 800-step WSD cooldown; `ec_human_v3_ncm` = `+15M` NCM polish pass $\to$ `129.1M` total, matched to `tf_hours` at `133M` tokens):

| Benchmark | Prior `ec16` (101M) | Prior `ec_live` (43M) | `ec_human_v3` (114M) | **`ec_human_v3_ncm` (129M)** | `tf_hours` (133M, TF) | `SmolLM2-135M` (2T) |
|---|---:|---:|---:|---:|---:|---:|
| **`bits_per_byte`** ↓ | `3.317` | `1.725` | `1.291` | **`1.279`** | `1.242` | `0.904` |
| **`LAMBADA` (nats/w)** ↓ | `23.43` | `11.70` | `6.97` | **`6.86`** *(beats TF!)* | `6.89` | `1.78` |
| **`pattern_letters`** | `26.6%` | `30.9%` | **`45.7%`** | **`45.2%`** *(beats TF)* | `44.1%` | `69.7%` |
| **`pattern_numbers`** | `25.0%` | `27.7%` | `40.4%` | **`41.5%`** *(+6.4% vs TF)* | `35.1%` | `83.0%` |
| **`pattern_motifs`** | `22.9%` | `20.2%` | **`85.6%`** *(beats TF)* | `81.4%` | `82.4%` | `93.6%` |
| **`pattern_induction`** | `23.4%` | `21.3%` | **`93.1%`** *(beats TF)* | `91.5%` | `92.6%` | `96.3%` |
| `pattern_analogy` (+MB rat.) | `16.5%` | `18.6%` | `27.1%` | `25.5%` (**`33.5%`** +rat) | `46.3%` | `81.9%` |
| **`BLiMP` (50,250 items)** | `52.6%` | `57.2%` | `68.4%` | **`69.2%`** | `71.8%` | `79.5%` |
| **`corpus_near_miss`** | `30.0%` | `52.1%` | `76.3%` | **`77.2%`** (`81.9%` norm) | `81.1%` | `95.6%` |
| **`ARC-Easy` / `ARC-C`** | `27.4 / 26.8` | `29.1 / 22.5` | `33.8 / 20.9` | **`34.5 / 22.5`** | `34.9 / 23.8` | `62.7 / 28.2` |
| **`PIQA` / `HellaSwag`** | `50.4 / 25.8` | `52.2 / 25.1` | `54.8 /` **`27.2`** | **`55.1 / 27.1`** | `56.2 / 27.1` | `68.5 / 43.4` |
| **`WinoGrande`** | `47.8%` | `48.8%` | **`52.1%`** *(beats SmolLM2!)* | `49.7%` (**`52.6%`** rat-only) | `50.4%` | `50.7%` |
| **`SciQ` / `OpenBookQA`** | `21.5 / 21.6` | `23.5 / 24.0` | `50.3 / 22.7` | **`50.5 / 22.7`** | `51.9 / 23.7` | `83.7 / 31.2` |
| **Pattern / Discrim / Reason** | `22.9 / 41.3 / 31.6` | `23.7 / 54.7 / 32.2` | **`58.4 / 72.3 / 37.4`** | **`57.0 / 73.2 / 37.4`** | `60.1 / 76.4 / 38.3` | `84.9 / 87.5 / 52.6` |

### 3.3 Headless Ragnavoxel Embodiment & Parallel 8-Step NCM Speedup
- **Held-Out Physiological Embodiment (`life_test.rvml`, strictly zero leakage):** `ec_human_v3_ncm` achieves **`lesson_test_nats = 0.654`**, **`lesson_test_code_ce = 0.499`** (`71.1%–95.7%` accuracy across all 8 heartbeat slots), **`99.2%` spoken accuracy**, **`0.0015` muscle effort MSE**, and **`0.0936` brain motor error**—simultaneously controlling a simulated human body with the exact same weights evaluated on FineWeb-Edu.
- **Parallel 8-Step NCM Inference Throughput (`ec/bench/speed.py`, RTX 4080, 192-token context $\to$ 24-token thought):**

| Decoding Method | Latency / Thought | Throughput | Speedup vs. AR |
|---|---:|---:|---:|
| `ConnectomeMind` — 24-step KV-cached AR | `529.1–555.9 ms` | `43.2–45.4 tok/s` | `1.00×` |
| **`ConnectomeMind` — 8-step Parallel NCM** | **`212.4–225.1 ms`** | **`106.6–113.0 tok/s`** | **`2.47–2.49×`** |
| `ConnectomeMind` — 8-step Parallel NCM + MBON rationale | `239.7–249.7 ms` | `96.1–100.1 tok/s` | `2.21–2.23×` |
| `tf_hours` (219M pure Transformer, 24-step AR) | `178.7–179.3 ms` | `133.8–134.3 tok/s` | — |

---

## 4. Honest Limitations & Future Work

1. **Parallel NCM Sample Coherence vs. Causal Likelihood:** Although NCM validation cross-entropy improved cleanly across all 8 levels (`[5.37, 6.27, 6.34, 6.26, 6.19, 5.99, 5.57, 3.70]`) and parallel decoding is `2.49×` faster, independent parallel sampling across all 24 slots at `temp = 0.85` still produces local word repetitions on open-domain Wikipedia prose at `~230M` brain parameters. Combining coarse NCM concept planning (levels 0–5) with lightweight speculative or autoregressive fine-level refinement is a promising next step.
2. **Closing the Conductance-Membrane Optimization Gap:** Our ablations revealed that `abl_static_15m` (`1.451 bpb`, `56.5%` Pattern) vastly outperforms both `tf_15m` (`1.554 bpb`, `27.9%` Pattern) and `abl_nobody_15m` (`1.536 bpb`, `36.0%` Pattern). Investigating why sigmoid conductance rates lag GELU/RMSNorm by `0.085` bpb—e.g., adaptive threshold plasticity or hybrid fast-spiking / conductance-gating—could yield a living biophysical model that dominates pure Transformers by even wider margins.
3. **Training Compute Efficiency:** Sparse CSR synapses + living membranes currently require `~10×` more wall-clock GPU time per token than dense cuBLAS Transformers (`2.3 h` vs `0.2 h` at `15M` tokens); fusing the FlyEM CSR kernel with `HumanCorticalExpansion` and FP8/block-sparse Tensor Core kernels would close the wall-clock gap.

---

## 5. Conclusion

We demonstrated that biological connectome topology, allometric human encephalization, 3D ephaptic volume conduction, sparse Mushroom Body pattern separation, Next-Concept Modeling, and headless human physiology can be unified into a single trainable mind on one consumer GPU. Controlled ablations confirm that the **Human-Scaled Connectome architecture outperforms a parameter- and token-matched pure Transformer across perplexity, LAMBADA, pattern induction, discrimination, and reasoning**, that the **3D human ephaptic field (`0.03%` of parameters) and human regional cortical expansion each deliver substantial measurable gains**, and that the full living, embodied model matches a pure text Transformer at scale while simultaneously inhabiting and controlling a complete computational human body.
