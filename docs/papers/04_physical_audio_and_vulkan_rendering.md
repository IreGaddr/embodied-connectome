# First-Principles Physical Audio Synthesis, Ray-Traced Acoustics, and the Ragnavoxel Vulkan 1.4 Rendering Architecture

**Ragnavoxel Technical White Paper Series — Paper 04**  
*Engine Subsystems:* `audio/`, `render/`, `rt/`, `neural/`, `voxel/`, `texture/`

---

## Abstract

Interactive engines usually depend on large pre-recorded audio sample libraries paired with hardware-restricted rendering pipelines. We present the acoustic and graphical backbone of **Ragnavoxel**, combining **100% physically synthesized, pascal-calibrated audio** with a **Vulkan 1.4 rendering stack** built for arbitrary-scale microvoxels, hundred-million-triangle scenes, and hardware-agnostic compute ray tracing. On the acoustic side, Ragnavoxel synthesizes every sound source from analytical and physical acoustics—Hertz/Johnson elastic–plastic modal impacts across 15 analytical geometries, Stribeck stick–slip friction, Grady brittle fracture, Minnaert bubble water acoustics, Curle/Ffowcs Williams–Hall aeroacoustics, McCaffrey fire plumes, Few's weak-shock lightning N-waves, and crank-synchronized hot-gas waveguide engine exhausts—propagated through a DDA ray-traced room acoustics engine (384 Fibonacci rays, 8-band ISO 9613-1 absorption, 1st/2nd-order image sources, portal diffraction) and `libmysofa` minimum-phase HRTF binaural spatialization. On the rendering side, a three-level microvoxel hierarchy ($1/64\ \text{m}$ default) with 3-pass hierarchical greedy meshing and GPU heightfield relief pairs with Nanite-style **Clustered Mesh LOD** (rendering 349M triangles in **9.5 ms**), **8K BC7 Virtual Textures** (reducing `597 MiB` of 8K assets to a `66.3 MiB` working set with zero frame-time penalty), **hardware-agnostic 8-wide CWBVH compute ray tracing** (`0.41–4.87 ms` on a 30M-face, 1,500-actor town square at `2560×1440`), and a **custom weight-space transformer neural upscaler** (`ResolveNetwork` + `DetailLayer`) alongside native DLSS, FSR 3.1, and XeSS integration.

---

## 1. Introduction

Both sound and light in Ragnavoxel share one architectural principle: **derive signals from geometry, material properties, and wave transport rather than static asset banks**. Just as Ragnavoxel's PBR materials read elemental composition directly from `matter::SubstanceLibrary`, its `AcousticLibrary` derives 8-band (`63 Hz–8 kHz`) absorption, internal damping $\eta$, Young's modulus, density, and surface roughness 1:1 from the exact same substance table.

```mermaid
flowchart LR
    M["matter::SubstanceLibrary<br/>E, rho, eta, roughness, absorption[8]"] --> AU["Physical Audio Voices (Pa @ 1m)<br/>Modal / Hertz / Stribeck / Minnaert<br/>Aero / Fire / Few Thunder / ICE"]
    AU --> RT_A["Ray-Traced Acoustics & HRTF<br/>384 Fibonacci DDA Rays + Image Sources<br/>Portal Diffraction + libmysofa Binaural"]
    M --> REN["Vulkan 1.4 Renderer<br/>1/64m Microvoxels + ClusterLod<br/>8K Virtual Textures + 8-Wide CWBVH RT"]
    REN --> UP["Temporal Resolve & Output<br/>ResolveNetwork / DLSS / FSR 3.1 / XeSS<br/>Post Material Graphs + HDR10 PQ"]
```

---

## 2. First-Principles Physical Audio Synthesis (`src/audio/`)

Every `PhysicalVoice` generates calibrated **acoustic pressure in pascals at 1 metre**, passed through soft-knee `Loudness` compression (`reference = 0.25` at `1 Pa / 94 dB SPL`, `knee = 1.0 Pa`, `ratio = 2.2`, `floor = 0.002 Pa`).

### 2.1 Analytical Modal Resonators, Contact & Brittle Fracture (`Modal.cpp`, `Contact.cpp`)
- **15 Analytical Geometries (`ModalShape`):** Computes closed-form eigenmodes for Euler–Bernoulli free–free beams (`beamRoot`: `4.730, 7.853, ...`), Warburton orthotropic plates, Leissa circular discs, thin cylindrical shells, Lamb elastic spheres, cuboids, Bessel membranes, and stiff strings. Mode decay $d = \pi f \eta_{\text{total}}$ sums material loss, support damping, and radiation efficiency via the **Leppington/Wallace plate edge formula** (`plateSigma`) and compact multipole radiation. `ModalBank` advances decaying complex phasors with sample-accurate `strikeAt` and exposes mechanical `admittance()` for coupled contact.
- **Hertz–Johnson Impacts (`hertzImpact`):** Computes contact duration $\tau = 2.87(m^{*2}/(R^* E^{*2} v))^{1/5}$ and viscoelastic restitution $e = \exp(-\frac{\pi}{2}\eta_c)$, transitioning to Johnson plastic denting when peak pressure $p_0 > 1.6 Y$, exciting paired `ModalBank`s plus rigid-body acceleration dipole jolts.
- **Stribeck Friction, Rolling, Granular Beds & Fracture:** Band-limited fractal brown-noise roughness drives per-sample stick vs. Stribeck slip $\mu(v) = \mu_k + (\mu_s - \mu_k)v_s/(v_s + |v_{\text{rel}}|)$ against combined modal admittance $Y_A + Y_B$. `GranularSound` synthesizes 7 footsteps/beds (`Gravel`, `Sand`, `Soil`, `Mud`, `Snow`, `Leaves`, `Grass`) including cold-snow grain squeaks and mud suction bubbles. `FractureSound` triggers when Hertz ring tension exceeds strength and kinetic energy exceeds $\frac{K_{Ic}^2}{E}\cdot 0.5 L^2$, generating Grady power-law crack pulses and ringing fragment modal banks.

### 2.2 Minnaert Water Acoustics, Aeroacoustics, Fire, Thunder & ICE Engines
- **Water & Bubbles (`Bubbles.cpp`):** Synthesizes individual oscillating bubbles at the **Minnaert frequency** $f_0 = 3.26 / r\ \text{Hz}$ with van den Doel damping $d(f) = 0.043 f + 0.0014 f^{1.5}\ \text{s}^{-1}$, depth-attenuated rising chirps $f(t) = f_0(1 + 0.1 d t)$, and Stokes/Davies–Taylor rise velocity across **7 water models**: `SplashSound` (Wagner slap + Duclaux pinch-off + $r^{-10/3}$ Garrett–Li–Farmer bubble cloud + Oguz–Prosperetti entrainment), `RainSound` (Marshall–Palmer drops + Atlas–Srivastava–Sekhon terminal speeds on 8 surfaces), `FlowSound` ($U^3$ turbulence), `SurfSound`, `BoilSound` (subcooled sizzle, nucleate/film boil, hot-metal quench), and `PourSound` (rising quarter-wave air column).
- **Aeroacoustics (`Aero.cpp`):** Strouhal Aeolian shedding ($f = \text{St}\,U/d$) with **Curle dipole pressure** $p_{\text{rms}} = \rho U^3 \text{St}\, C_L' \sqrt{3Ld}/(4c)$, rotating `SwishSound` with **Ffowcs Williams–Hall trailing-edge noise** ($p^2 \propto \rho^2 U^5 L \delta / c$), flapping `WingSound`, and dual-OU gust `WindSound` with Phillips $U^3$ foliage flutter and Rossiter/Helmholtz cavity lock-in.
- **Fire & Thunder (`FireSound.cpp`):** McCaffrey buoyant plume velocity $U = 1.9 Q_{\text{kW}}^{1/5}$, combustion acoustic power $W = 6\times 10^{-4} M^3 Q$, puffing at $1.5/\sqrt{D}$, and Poisson steam-pocket monopole bursts exciting a modal log bank. `ThunderSound` constructs a 3D tortuous branched lightning channel and integrates **Few's weak-shock N-wave** per segment with cylindrical-to-spherical decay, $\text{sinc}$ directivity, atmospheric lapse-rate shadow refraction (`-25 dB` diffracted), and ISO 9613-1 air absorption.
- **Internal Combustion & Vehicles (`EngineSound.cpp`):** Accepts live crank-stepped mass flow (PLL-locked `40 ms` buffer) or procedural firing-order blowdown with cam-overlap burn scatter, X-pipe/H-pipe dual banks, a hot-gas exhaust **digital waveguide** ($c_g = \sqrt{1.35\cdot 287\cdot T_g}$, 4 muffler geometries) radiating as a tailpipe monopole, intake Helmholtz airbox, turbo blade-passing tone + **Lighthill $U^8$ quadrupole blow-off jet**, modal cast-iron engine block strikes, gear mesh, and tyre stick–slip squeal/spray.

### 2.3 Ray-Traced Room Acoustics, Portal Diffraction & HRTF (`RayAcoustics.cpp`, `Propagation.cpp`, `Hrtf.cpp`)
`RayTracer` traces `384` Fibonacci-sphere rays up to `32` bounces (`3 s` max, `1.5 ms/step` budget) through voxel `AcousticGeometry` via Amanatides–Woo DDA, accumulating 8-band wall absorption, Lambert/specular scattering, ISO 9613-1 air loss, Schroeder backward-integrated per-band $\text{RT}_{60}$, and **1st- and 2nd-order image-source early reflections** off the top 12 discovered wall planes. `Propagator` compares line-of-sight mass-law wall transmission against shortest-path portal diffraction (re-aiming apparent azimuth toward the last visible opening). Finally, `HrtfSet` / `Binaural` loads `mit_kemar.sofa` via `libmysofa`, extracts minimum-phase trimmed FIR filters (`1%` energy threshold), crossfades direction changes, and applies smoothed `20 ms` fractional ITD delay lines.

---

## 3. Vulkan 1.4 Rendering, Microvoxels, Clustered Meshes & Virtual Textures

Ragnavoxel targets **strict Vulkan 1.4** (`VK_API_VERSION_1_4`, requiring core `pushDescriptor`, `dynamicRenderingLocalRead`, `dynamicRendering`, `synchronization2`, and `bufferDeviceAddress`), reverse-Z depth, unified perspective/orthographic shaders, and a 51-opcode 32-register GPU/CPU material graph VM (`MaterialGraph`, `0.19–0.34 ms` per post-process graph at `1600×900`).

### 3.1 Three-Level Microvoxel Hierarchy & Heightfield Relief (`voxel/`, `shaders/quad_shade.glsl`)
Worlds store a fixed 3-level hierarchy: **Chunk = $16^3$ blocks**, **Block = $8^3$ bricks**, **Brick = $8^3$ microvoxels** (512 voxels/brick), with a runtime-configurable voxel edge `rv::voxelSize()` defaulting to **`1/64 m`** (`16 m` chunks; range `1/4096 m` to `16 m`). Uniform blocks/bricks collapse to single 32-bit tags (`kRefBit = 0x80000000u`), while detailed bricks palette-pack at `1/2/4/8/16` bits/voxel. The **3-pass hierarchical greedy mesher** merges blocks → bricks → microvoxels with cross-level coplanar coalescing, 6-bit microvoxel stair-tilt normals, and **35+ procedural GPU heightfield relief patterns** reaching up to one brick off faces.

### 3.2 Nanite-Style Clustered Mesh LOD (`render/ClusterLod.cpp`, `shaders/actor_clusters.comp`)
Any rigid actor mesh $\ge 16{,}384$ triangles is automatically partitioned into $\le 128$-triangle clusters, grouped 4-at-a-time along shared borders, simplified $50\%$ with locked boundaries (preserving seams, creases, and material borders), and stacked into an error-monotonic DAG reusing the original vertex buffer (indices only). A 1M-triangle statue cuts in **`0.7 s`** on workers and reloads from Zstd `.rvcl` cache in **`60 ms`**.

Each frame, `actor_clusters.comp` evaluates the stateless crack-free cut (`ownError <= 1 px && parentError > 1 px`), frustum + normal-cone culling, and **two-phase Hi-Z occlusion culling** (testing previous-frame reprojection first, rebuilding the depth pyramid, then rescuing newly disoccluded clusters in the same frame), emitting one `vkCmdDrawIndexedIndirectCount` per draw list.

### 3.3 8K BC7 Virtual Textures (`texture/VirtualTexture.cpp`, `shaders/virtual_texture.glsl`)
Textures $\ge 4096^2$ are transparently split into a resident $\le 512^2$ **tail** and `256×256` Zstd tiles in `.rvvt` files. On GPU, resident pages expand to **`288×288`** (`16`-texel wrapped border for hardware `16×` anisotropic filtering plus a `144×144` lower mip for hardware trilinear) via raw BC block copies—zero re-encoding—inside per-format `64 MiB` stores. Shaders replace `textureGrad` with `vtSampleGrad`, recording missing pages into a GPU feedback bitmap (deferred terrain + rotating `1/16`-pixel `actor_vt_feedback.frag`) streamed coarsest-first at up to 16 pages/frame with 8-frame LRU protection.

---

## 4. Hardware-Agnostic Compute Ray Tracing & Weight-Space Neural Upscaling

### 4.1 8-Wide Compressed BVH Compute Ray Tracing (`rt/WideBvh.hpp`, `shaders/rt_*.comp`)
To run ray tracing on **every Vulkan 1.4 GPU without requiring RT cores (`VK_KHR_ray_query`)**, Ragnavoxel builds an **8-wide SAH BVH** in two layouts:
- **CPU `WideBvh`:** 8-lane AoSoA (`224 B/node`) for SIMD traversal (`walkWide`) powering parallel ECS ray queries.
- **GPU `Cwbvh`:** **80-byte compressed 8-wide nodes** with 8-bit quantized child AABBs, octant-ordered child slots (eliminating per-ray sorting), `12 B/terrain face`, and breadth-first node order for bottom-up GPU refits (`rt_refit.comp`, refitting **124 skinned actors in `0.37 ms`**).

The ray pipeline executes adaptive shadow-classified sun shadows, single-sample weighted shadows across up to `128` lattice-culled local lights, 1-bounce GI + AO, glossy/water mirror reflections, a dynamic **GPU-timestamp budget governor** (`planRays`, holding a `3.0 ms` budget at `2.96 ms`), and an unbiased GGX VNDF (Heitz 2018) + Snell glass path-traced reference mode (`rt_path.comp`).

### 4.2 Custom Weight-Space Neural Upscaler (`neural/ResolveNetwork.cpp`, `DetailLayer.cpp`)
Alongside native **NVIDIA DLSS** (Transformer presets K/M/L), **AMD FSR 3.1**, and **Intel XeSS**, Ragnavoxel ships its own lightweight temporal neural upscaler (`Upscaler::Neural`) with all weights compiled directly into SPIR-V specialization constants (`kSpecCount`):
1. **`ResolveNetwork` (`neural_upscale.comp`):** Runs a 1-layer per-pixel transformer over **10 tokens $\times$ 24 features** ($3\times 3$ jittered render samples + 1 Catmull–Rom reprojected history token). A 6-unit residual ReLU FFN performs exact YCoCg variance-box clamping in reversibly tone-compressed HDR space, while a single attention head combines a Gaussian tent, **analytic terrain quad edge-product pixel coverage** (`edgeProductCoverage`), exact `surfaceIdentity` disocclusion (`absentPenalty = 40.0`), and `reactivePenalty = 8.0`.
2. **`DetailLayer` (`neural_detail.comp`):** Applies a learned $5\times 5$ residual sharpening kernel (ridge least-squares fit against 16× SSAA ground truth) clamped to the $3\times 3$ neighbourhood plus slack to eliminate ringing.

---

## 5. Measured Performance Benchmarks (RTX 4080 Laptop GPU)

All timings are measured directly on an RTX 4080 Laptop GPU and documented in `docs/ENGINE.md`:

| Subsystem | Scene / Workload | Measured Result |
|---|---|---|
| **Clustered Meshes** (`rv_PbrRange`) | 256 × 1M-tri statues (**127M tris** in view, `1600×900`) | **7.9 ms** (4.1M tris drawn) vs. **67 ms** whole (`8.5×` speedup) |
| **Clustered Meshes** | 576 × 1M-tri statues (**349M tris**, `1600×900`) | **9.5 ms** (6.1M tris drawn); cut `0.7 s`, cache load `60 ms` |
| **8K Virtual Textures** | Seven `8192×8192` BC7 textures (`1600×900`) | **66.3 MiB** GPU memory vs. **597 MiB** whole (`9.0×` savings); **2.50 ms** (parity with whole `2.41–2.58 ms`) |
| **Compute Ray Tracing** (`2560×1440`) | Village green (9 actors) | Low **0.11 ms** / Med **0.44 ms** / High **0.72 ms** / Ultra **2.65 ms** |
| **Compute Ray Tracing** (`2560×1440`) | Town square (**30M faces**, 1,500 actors, 230 posed, 771 MiB RT scene) | Low **0.41 ms** / Med **2.77 ms** / High **4.87 ms** / 124 skinned refits **0.37 ms** / 3 ms governor holds **2.96 ms** |
| **Upscaling vs. 16× SSAA** (`1080p`, 241 frames) | LostVale meadow walk (`rvneural compare`) | DLSS Quality: **0.142 FLIP / 23.6 dB**; FSR 3.1 Quality: **0.157 / 23.1 dB**; DLAA: **0.104 / 26.5 dB** |
| **Probes + SSR / Lights / Post / HDR10** | `1662×914` to `2560×1440` | Probes+SSR **0.4 ms** (19 MB); 3 lamps **+0.2 ms**; Post graphs **0.19–0.34 ms**; HDR10 **+0.13 ms** (noise floor) |

---

## 6. Conclusion

Ragnavoxel demonstrates that an independent C++20/Vulkan 1.4 engine can replace both static audio sample banks and hardware-locked graphics stacks with unified physical computation. By grounding sound in analytical mechanics and ray-traced wave transport while pairing microvoxels, Nanite-class clustered LOD, 8K virtual texturing, 80-byte CWBVH compute ray tracing, and analytic-coverage neural upscaling, the engine delivers high-density physical worlds at real-time frame budgets on a single laptop GPU.
