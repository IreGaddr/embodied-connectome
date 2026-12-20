# Chemically and Biologically Modeled Human Hair in Real Time: From Keratin Stoichiometry and Melanin Spectral Transport to Multi-Million-Point GPU Strand Dynamics

**Ragnavoxel Technical White Paper Series — Paper 02**  
*Engine Subsystems:* `bio/Hair`, `quantum/Optics`, `humanity/Scalp`, `humanity/Ageing`, `humanity/BodyHair`, `anim/Hair*`, `actor/BodyHairs`, `render/RendererHair`, `shaders/hair_*`

---

## Abstract

Real-time hair rendering and simulation in interactive graphics traditionally decouples appearance from material chemistry: artists author arbitrary RGB albedos, specular roughness scalars, and spring constants detached from the physical fibre they represent. We present the **Ragnavoxel Hair Pipeline**, an end-to-end computational architecture that grounds human hair appearance, aging, hygiene, morphology, and real-time GPU rendering in molecular stoichiometry, visible-spectrum radiative transfer, follicular endocrinology, and inextensible rod mechanics. Starting from Robbins' 18-amino-acid human keratin polypeptide and **14 mass-balanced biochemical reactions**, the engine computes refractive indices directly from atomic molar refractions via the Lorentz–Lorenz equation, derives strand and bulk hair colours from 36-band (380–730 nm) eumelanin and pheomelanin absorption spectra over Cauchy–Ramanujan elliptical chords, and integrates photobleaching, cuticle weathering, peroxide oxidation, and 8-lipid scalp sebum wicking along the strand's chronological growth history. Morphologically, an offline Kirchhoff elastic-rod solver computes gravity-opened helical coils across the 8 Andre Walker curl classes and grows 50,000–60,000 scalp strands alongside 17 androgen-regulated body-hair regions (70,000–100,000 hairs laid in ~65 ms). At runtime, a single Vulkan 1.4 compute dispatch evaluates SOA-interleaved Dynamic Follow-The-Leader (DFTL) inextensible chains—simulating a **20,000-lock hero groom (480,000 control points) in under 2.0 ms** and a **100-head crowd (2.4 million control points) in under 4.0 ms** with `< 0.05 mm` CPU–GPU parity—followed by procedural vertex-buffer-free ribbon rasterization with Marschner/Karis R/TT/TRT scattering, elliptical twist-facet glitter, and stochastic TAA sub-pixel coverage.

---

## 1. Introduction

Human hair is simultaneously a biopolymer composite, an optical waveguide, a lipid-wicking porous medium, an endocrine target organ, and a densely packed system of inextensible elastic rods. Traditional game engines approximate these facets with disconnected heuristics: colour pickers instead of melanin concentrations, uniform roughness instead of root-to-tip photodegradation and sebum creep, and artist-tuned spring chains unrelated to cross-sectional geometry.

Ragnavoxel unifies these domains across four coupled layers:

```mermaid
flowchart LR
    A["Molecular Layer<br/>18-AA Keratin + 14 Reactions<br/>Eumelanin / Pheomelanin / Sebum"] --> B["Optical & Aging Layer<br/>Lorentz-Lorenz IOR<br/>36-Band Spectral Transport<br/>8-Knot Strand History"]
    C["Follicular & Endocrine Layer<br/>DHT / Hamilton-Norwood / Ludwig<br/>17 Body Regions + Scalp Sebum"] --> B
    C --> D["Offline Mechanics<br/>Kirchhoff Helical Table<br/>Banded-Cholesky Rod Growth"]
    D --> E["Real-Time Vulkan 1.4 GPU<br/>Single-Dispatch SOA DFTL<br/>Keep-Out + Marschner Ribbons"]
    B --> E
```

Every physical law implemented on the GPU (`shaders/hair_dynamics.comp`, `shaders/hair_keepout.comp`, `shaders/hair_groom.glsl`, `shaders/hair_strand.frag`) is mirrored line-for-line in C++20 reference code and held to deterministic parity by automated CPU and Vulkan timestamp test suites.

---

## 2. Molecular Keratin & Biochemical Reaction Network

### 2.1 Keratin Polypeptide Stoichiometry
Rather than treating "hair" as an opaque material tag, `rv::bio::standardHairChemistry()` (`src/bio/Hair.cpp`) synthesizes `hair_keratin` directly from Robbins' whole-human-hair amino acid distribution (`keratinResidues()`, 18 residues summing to 100.0):

| Residue | Share (%) | Residue | Share (%) | Residue | Share (%) |
|---|---:|---|---:|---|---:|
| Cysteine (`Cys`) | 18.0 | Glycine (`Gly`) | 6.5 | Isoleucine (`Ile`) | 2.5 |
| Serine (`Ser`) | 11.0 | Valine (`Val`) | 6.0 | Lysine (`Lys`) | 2.5 |
| Glutamic acid (`Glu`) | 11.0 | Leucine (`Leu`) | 6.0 | Tyrosine (`Tyr`) | 2.0 |
| Proline (`Pro`) | 8.5 | Arginine (`Arg`) | 5.5 | Phenylalanine (`Phe`) | 1.5 |
| Threonine (`Thr`) | 7.0 | Alanine (`Ala`) | 5.0 | Histidine (`His`) | 1.0 |
| — | — | Aspartic acid (`Asp`) | 5.0 | Tryptophan (`Trp`) / Methionine (`Met`) | 0.5 / 0.5 |

`proteinOf(substances, residues, count = 200, bridged = 1.0)` constructs a 200-residue polypeptide by summing atomic counts across residues, dehydrating each peptide bond (`count - 1` subtractions of $\text{H}_2\text{O}$), and oxidizing cysteine thiol pairs into cystine disulfide ($\text{S–S}$) cross-links (`-2 H` per bridge). At `bridged = 1.0`, the resulting chain contains 36 cysteines and 1 methionine (**37 sulphur atoms**, `~4.5–5.5%` S and `~15–17%` N by mass, mean residue mass `~106 g/mol`), matching analytical human keratin assays.

Bulk hair (`hair`) is represented as a physical mixture of `0.85 hair_keratin + 0.12 water + 0.03 methyleicosanoic_acid` (18-MEA, $\text{C}_{21}\text{H}_{42}\text{O}_2$, the covalently bound outer cuticle lipid layer), yielding dry keratin density $\rho_k = 1310\ \text{kg/m}^3$, bulk density $1300\ \text{kg/m}^3$, specific heat $1600\ \text{J/(kg}\cdot\text{K)}$, thermal conductivity $0.37\ \text{W/(m}\cdot\text{K)}$, Young's modulus $E = 3.9\ \text{GPa}$, tensile strength $200\ \text{MPa}$, ignition temperature $233\ ^\circ\text{C}$ ($506.15\ \text{K}$), and autoignition at $590\ ^\circ\text{C}$ ($863.15\ \text{K}$).

### 2.2 Fourteen Mass-Balanced Biochemical Reactions
The chemistry engine registers **14 stoichiometrically balanced reactions** (`kReactions` in `src/bio/Hair.cpp`), each verified for exact elemental conservation and reaction enthalpy in `tests/HairMatterTests.cpp`:

| Category | Reaction | Balanced Stoichiometry | Physical Role |
|---|---|---|---|
| **Melanogenesis** | Eumelanin synthesis | $\text{Tyr} + 2\,\text{O}_2 \to \text{Eumelanin} + \text{CO}_2 + 3\,\text{H}_2\text{O}$ | Brown/black pigment |
| | Pheomelanin synthesis | $2\,\text{Tyr} + 2\,\text{Cys} + 3\,\text{O}_2 \to 2\,\text{Pheomelanin} + 6\,\text{H}_2\text{O}$ | Red/yellow pigment |
| **Pigment Oxidation** | Peroxide bleaching | $\text{Eumelanin} + 6\,\text{H}_2\text{O}_2 \to \text{PTCA} + \text{CO}_2 + 6\,\text{H}_2\text{O}$ | $1.387\ \text{kg H}_2\text{O}_2/\text{kg}$, exothermic |
| | Photobleaching | $\text{Eumelanin} + 3\,\text{O}_2 \to \text{PTCA} + \text{CO}_2$ | Solar lightening |
| **Disulfide Bonds** | Keratin bridging | $4\,\text{Cys} + \text{O}_2 \to 2\,\text{Cystine} + 2\,\text{H}_2\text{O}$ | Follicular keratinization |
| | Cystine bleaching | $\text{Cystine} + 5\,\text{H}_2\text{O}_2 \to 2\,\text{Cysteic acid} + 4\,\text{H}_2\text{O}$ | Bleaching cuticle damage |
| | Cystine weathering | $2\,\text{Cystine} + 5\,\text{O}_2 + 2\,\text{H}_2\text{O} \to 4\,\text{Cysteic acid}$ | UV/weather degradation |
| | Permanent waving | $\text{Cystine} + 2\,\text{TGA} \to 2\,\text{Cys} + \text{DTGA}$ | Thioglycolic reduction |
| | Lye relaxing | $\text{Cystine} \to \text{Lanthionine} + \text{S}$ | Irreversible alkali cleavage |
| **Sebum & Hygiene** | Lipogenesis | $4\,\text{Glucose} + \text{O}_2 \to \text{Palmitic acid} + 8\,\text{CO}_2 + 8\,\text{H}_2\text{O}$ | $2.81\ \text{kg glucose/kg}$ lipid |
| | Esterification | $\text{Glycerol} + 3\,\text{Palmitic acid} \to \text{Triglyceride} + 3\,\text{H}_2\text{O}$ | Sebocyte synthesis |
| | Flora lipolysis | $\text{Triglyceride} + 3\,\text{H}_2\text{O} \to \text{Glycerol} + 3\,\text{Palmitic acid}$ | Free fatty acid odour |
| | Peroxidation | $\text{Squalene} + \text{O}_2 \to \text{Squalene peroxide}$ | Rancidity ($0.078\ \text{kg O}_2/\text{kg}$) |
| | Saponification | $\text{Triglyceride} + 3\,\text{NaOH} \to \text{Glycerol} + 3\,\text{Soap}$ | Alkaline cleansing |

---

## 3. Spectral Melanin Optics, Photobleaching & Sebum Film Physics

### 3.1 Refractive Index from Atomic Molar Refraction
Rather than hard-coding Fresnel $F_0 = 0.04$, Ragnavoxel derives refractive indices directly from molecular formulas via Eisenlohr–Vogel atomic molar refractions (`quantum::molarRefraction` in `src/quantum/Optics.cpp`: H $= 1.100$, C $= 2.418$, N $= 2.65$, O $= 1.64$, S $= 7.8\ \text{cm}^3/\text{mol}$, plus $+1.733$ per $\text{C=C}$ double bond, capturing aromatic rings in Phe, Tyr, Trp, His) and the Lorentz–Lorenz relation:

$$\frac{n^2 - 1}{n^2 + 2} = \frac{\rho}{M}\, R_m$$

This reproduces measured values automatically: dry keratin $n_k \approx 1.537\text{–}1.55$, 8-lipid sebum $n_s \approx 1.458\text{–}1.47$, and water $n_w \approx 1.333$. Hydrated fibres (`bio::Fibre::water` $w \in [0.05, 0.30]$, default $0.12$) combine keratin and water volume fractions through `mixedIndex`, continuously lowering Fresnel reflectance as moisture rises.

### 3.2 36-Band Visible Spectral Transport & Melanin Absorption
Hair colour is integrated over a **36-band visible spectrum** (`quantum::Spectrum`: $\lambda \in [380, 730]\ \text{nm}$ at $10\ \text{nm}$ resolution) illuminated by CIE D65 (`daylight()`) and projected via the Wyman–Sloan–Shirley analytical CIE 1931 observer (`observer()`) into D65 white-balanced linear sRGB (`colourOf()`).

Mass-specific absorption spectra (`src/bio/Hair.cpp`) model brown/black **eumelanin** ($\text{C}_8\text{H}_5\text{NO}_2$, $\rho = 1700\ \text{kg/m}^3$), red/yellow **pheomelanin** ($\text{C}_{12}\text{H}_{12}\text{N}_2\text{O}_5\text{S}$, $\rho = 1600\ \text{kg/m}^3$, including its $480\ \text{nm}$ trichochrome band), and the faint blue absorption of unpigmented keratin:

$$a_{\text{eu}}(\lambda) = 2650 \left(\frac{\lambda}{500\ \text{nm}}\right)^{-3.33}\ \text{m}^2/\text{kg}$$
$$a_{\text{ph}}(\lambda) = 1900 \left(\frac{\lambda}{500\ \text{nm}}\right)^{-5.66} + 3000 \exp\!\left[-\left(\frac{\lambda - 480\ \text{nm}}{55\ \text{nm}}\right)^2\right]\ \text{m}^2/\text{kg}$$
$$a_k(\lambda) = 300 \left(\frac{\lambda}{450\ \text{nm}}\right)^{-6.0}\ \text{m}^{-1}$$

For a fibre with melanin mass fractions $(c_{\text{eu}}, c_{\text{ph}})$, diameter $d$ ($75\ \mu\text{m}$ default), and cross-section aspect ratio $q = \text{narrow}/\text{wide}$ (`section`), total attenuation is $a(\lambda) = \rho_k(c_{\text{eu}} a_{\text{eu}} + c_{\text{ph}} a_{\text{ph}}) + a_k(\lambda)$. Mean internal optical path length is evaluated via Cauchy's theorem ($\bar{\ell} = \pi A / P$) using Ramanujan's ellipse perimeter for semi-axes $d/\sqrt{q}$ and $d\sqrt{q}$ (`quantum::meanChord`). Single-fibre transmittance follows Beer–Lambert $T(\lambda) = \exp(-a(\lambda)\bar{\ell})$, while bulk head-of-hair diffuse reflectance applies the multi-scattering diffusion law matching Chiang et al.:

$$R_{\text{head}}(\lambda) = \exp\!\left(-1.9\,\sqrt{a(\lambda)\,\bar{\ell}}\right)$$

An inverse pigment solver (`pigmentFor(colour, like)`) maps any desired RGB shade back into physical $(c_{\text{eu}}, c_{\text{ph}})$ via a $36 \times 36$ log-space search over $[10^{-6}, 0.12]$ followed by 200-step shrinking $9 \times 9$ luminance-and-hue refinement. Six botanical dye molecules (`lawsone` henna, `juglone` walnut, `indigotin` indigo/woad, `alizarin` madder, `crocetin` saffron, `luteolin`) and a **43-shade palette** (`anim/HairPalette.cpp`: 20 Fischer–Saller naturals, 9 historical plant/mineral dyes, 14 synthetics) build cleanly atop this physical base, with regrowth smoothstepped across $\pm 4\ \text{mm}$ at the scalp.

### 3.3 Chronological Photobleaching, Cuticle Weathering & Selective Peroxide Lift
Because human hair grows at $v_g = 1.25\ \text{cm/month}$ (`kHairGrowth`), a point $s$ metres from the scalp has chronological age $t(s) = s / v_g$. `strandAlong()` integrates solar photolysis and mechanical cuticle abrasion from root to tip:

- **Self-shielded photolysis:** Internal band irradiance is attenuated by the strand's own absorption, $f_{\text{in}}(\lambda) = (1 - e^{-a(\lambda)\bar{\ell}}) / (a(\lambda)\bar{\ell})$, driving `quantum::photolysisRate` with quantum yields $\Phi_{\text{eu}} = 2.5 \times 10^{-7}$ and $\Phi_{\text{ph}} = 1.6 \times 10^{-7}$ (`kVisibleShare = 0.45`). Dark hair naturally self-shields while lighter strands bleach rapidly at the tips.
- **Cuticle weathering:** Mechanical wear ($\tau = 1\text{–}5\ \text{yr}$ scaled by `care`) plus solar cystine oxidation (`4000 h` noon sun) reduces cuticle integrity $c_{\text{cut}}(s)$, inflating roughness by $1 + 0.9(1 - c_{\text{cut}})$. The profile is sampled into **8 knots** (`kHairGrownKnots = 8`) and uploaded in `GpuHairGroom::strand[8]`.
- **Peroxide bleaching (`peroxideBleach`):** Given peroxide dose $D = \text{strength} \cdot t$ (20 vol $= 0.06$, 40 vol $= 0.12$), pigments decay at distinct kinetic rates:
  $$c_{\text{eu}}' = c_{\text{eu}}\,e^{-9.7\times 10^{-3} D}, \qquad c_{\text{ph}}' = c_{\text{ph}}\,e^{-3.4\times 10^{-3} D}, \qquad \text{damage} = 1 - e^{-2.7\times 10^{-3} D}$$
  Because eumelanin oxidizes nearly $3\times$ faster than pheomelanin, dark hair physically lifts through warm red and orange stages into pale yellow—matching real salon bleaching without hand-authored colour ramps.

---

## 4. Follicular Biology, Scalp Sebum Dynamics & Whole-Body Hair

### 4.1 Scalp Sebum Physiology, Wicking & Hygiene
`humanity/Scalp.cpp` models the scalp ($A_{\text{scalp}} = 0.06\ \text{m}^2$, $1.7 \times 10^6\ \text{hairs/m}^2 \approx 102\text{k}$ hairs) secreting Picardo's 8-lipid sebum mixture (43% triglycerides, 25% wax esters, 12% squalene, 6% sapienic acid, 6% palmitic acid, 4% cholesteryl esters, 2% diglycerides, 2% cholesterol; $\rho = 910\ \text{kg/m}^3$) at adult baseline $5.0 \times 10^{-8}\ \text{kg/(m}^2\cdot\text{s)}$ ($\approx 0.25\ \text{g/day}$), modulated by sex ($0.75\times$ female), androgen sensitivity, age curve (newborn maternal surge → child floor → puberty → prime 18–28 → postmenopausal/elderly decline), and the Cunliffe–Burton thermal law $1.10^{T - 307.15\ \text{K}}$ ($+10\%/^\circ\text{C}$).

Over substeps $\le 900\ \text{s}$ (`stepScalp`), sebum wicks onto hair strands at a rate governed by cross-sectional ellipticity (`oilSpread(section) = 0.125 + 0.875 * smoothstep(0.55, 0.85, section)`—straight round hair wicks at $1.0$, tight 4a coils at $0.125$, explaining why coiled hair remains dry at the tips while straight hair greases rapidly). The oil front advances diffusively ($\Delta r^2 = 2\,k_{\text{creep}}\,\text{spread}\,(0.3 + 2.3\,\text{handling})\,\Delta t$, $k_{\text{creep}} = 8.2 \times 10^{-9}\ \text{m}^2/\text{s}$), scalp flora hydrolyze triglycerides via $Q_{10}$ kinetics into free fatty acids, squalene peroxidizes in sunlight ($\tau = 6\ \text{h}$) and darkness ($\tau = 20\ \text{d}$), and dust adheres proportionally to oiliness. Washing with plain water removes `15%` of sebum and `70%` of dust; adding soap removes `~94%` of sebum and `~97%` of dust. Film thickness $h$ (normalized to the $0.4\ \mu\text{m}$ cuticle scale step) smooths roughness via $1 - e^{-h / 0.4\ \mu\text{m}}$ and blends surface Fresnel reflectance toward `coatedReflectance(n_sebum, n_fibre)`.

### 4.2 Endocrine Aging, Alopecia & 17-Region Body Hair
- **Greying (`humanity/Ageing.cpp`):** Endogenous $\text{H}_2\text{O}_2$ accumulation from declining follicular catalase depletes melanocyte stem cells following $\text{pigment} = \exp[-(1 + 1.5\,\text{smoke})(\max(0, \text{age} - \text{onset})/42)^{1.7}]$, rendered per-strand as binary unpigmented ivory hairs.
- **Androgenic Alopecia:** Lifetime dihydrotestosterone exposure integrates in 0.25-year steps from age 10 into male **Hamilton–Norwood stages 1–7** (temple bays, vertex crown, top bridge) and female **Ludwig grades 0–3**, alongside universal senescent thinning ($-22\%$ density, $-15\%$ calibre).
- **17-Region Body Hair & Lashes (`humanity/BodyHair.cpp`, `actor/BodyHairs.cpp`, `anim/HairLashes.cpp`):** Seventeen anatomical regions (Chest through Toes) store literature densities (`12–32 / cm²`), two-phase anagen/telogen cycles (`30–150 d` / `60–130 d`), bore (`60–110 µm`), tilt, and curl. Adrenal and testicular androgen drives activate terminalization via a cubic Hill curve (`17-year` late-region exposure ramp). `layBodyHair` places individual follicles on skinned bind-pose triangles, masks clothed regions, clusters `12 mm` patches, and tracks the nearest skin vertex for breathing/blendshape carriage—laying **70,000–100,000 adult male body hairs in ~65 ms**, alongside **260 upper + 150 lower eyelashes per eye**.

---

## 5. Kirchhoff Elastic Growth & Real-Time GPU DFTL Dynamics

### 5.1 Eight Walker Curl Classes & Gravity-Opened Helical Springs
`anim/HairGrowth.cpp` and `anim/HairFibre.cpp` parameterize the **8 Andre Walker curl classes** (`1`, `2a`–`2c`, `3a`–`3c`, `4a`) by unloaded radius ($200\ \text{mm} \to 2.6\ \text{mm}$), pitch ($1.5\ \text{m} \to 11\ \text{mm}$), ellipticity ($1.20 \to 1.75$), and intrinsic twist ($3 \to 100\ \text{turns/m}$). To capture how gravity stretches tight helices near the root while leaving tips coiled, `hairHelixTable` minimizes the dimensionless Kirchhoff rod energy per unit length with $GJ/EI = 0.75$ (`kHairTwistToBend`):

$$U(\kappa, \tau) = \frac{1}{2}(\kappa - \kappa_0)^2 + \frac{1}{2}\frac{GJ}{EI}(\tau - \tau_0)^2 - \frac{F}{EI}\frac{\tau}{\sqrt{\kappa^2 + \tau^2}}$$

over a $420 \times 900$ $(\kappa, \tau)$ grid across 48 log-spaced tensions up to $40\kappa_0^2$. During offline groom authoring (`hairGrowLocks`), clamped thin elastic rods grow incrementally from $12\ \text{mm}$ stubs using an implicit **5-diagonal banded Cholesky** bending solver $(I + c D_f^T D_f) y = \text{rhs}$ with $L_b = (EI / \rho A g)^{1/3}$, coupled with $12\ \text{mm}$ voxel crowding pressure, SDF body/hat contact, and Coulomb friction ($\mu = 0.4$). On 8 CPU cores, a **26,000-hair / 265-lock groom grows in 5 s** (~100× faster than the Python/NumPy reference).

### 5.2 Compact Parametric Groom & Fine-Strand Mode
Binary `.groom` (`RVHG` v1) assets store 32-byte `HairLock` descriptors, 32-byte `HairPoint` control vertices (octahedral `snorm16` normals, 4-bone skinning weights), and 16-byte `HairStrand` records. Both CPU (`hairStrandPoint`) and GPU (`shaders/hair_groom.glsl`) reconstruct every strand identically:

$$\mathbf{x}(s) = \mathbf{C}(s) + \mathbf{f}\cdot\text{apart}(s) + \mathbf{N}(s)\,a(s) + \mathbf{B}(s)\,b(s)$$
$$a(s) = c_x\,c(s)(1-\text{apart}) + r(s)\cos(\theta(s)+\phi) + w_x(s)$$
$$b(s) = c_y\,c(s)(1-\text{apart}) + r(s)\sin(\theta(s)+\phi) + w_y(s)$$

where $\mathbf{C}(s)$ is a Catmull–Rom spline over power-spaced ($u^{1.5}$) control points and $(w_x, w_y)$ is quadratic-in-$u$ seeded frizz. For straight and wavy grooms (`1`–`2c`), **fine-strand mode** blends up to 16 nearest guide locks while respecting hair partings (`cos < 0.2` splits cleanly across parts) and disabling clump self-shadowing (`open = 1`).

### 5.3 Single-Dispatch SOA GPU Dynamics (DFTL) & Keep-Out Collision
Real-time motion runs in `shaders/hair_dynamics.comp` (`anim/HairGpu.cpp`), implementing **Müller et al.'s Dynamic Follow-The-Leader (DFTL)** inextensible chain solver in `ceil(dt * 240)` substeps (clamped to `[1, 16]`):

1. **Upright-rest gravity:** Subtracts rotated rest gravity $\mathbf{g}_{\text{felt}} = \mathbf{g}_{\text{model}} - \mathbf{R}_{\text{root}}(0, -|\mathbf{g}|, 0)^T$ so styled upright hair does not sag unnaturally while tilted hair hangs freely.
2. **Root-to-tip integration:** Applies bend velocity damping, aerodynamic drag ($\text{drag}=1.5\ \text{s}^{-1}$, $\text{damping}=2.5\ \text{s}^{-1}$), decaying follow-tie $(1-u)^4$ and shape-tie $(1-u)^2$ spring constraints, exact inextensibility projection onto rest segment lengths, and bind-pose-relative capsule collision.
3. **DFTL velocity correction:** Corrects parent velocity $\mathbf{v}_{j-1} \leftarrow \mathbf{v}_{j-1} - \Delta\mathbf{p}_j \cdot (\text{lengthDamping}/h)$ to remove artificial trailing drag.
4. **Memory coalescing:** All control points and state buffers (`x`, `v`, `last`, `now`) are **SOA-interleaved across locks** (`slot = j * numLocks + k`) so each 64-thread workgroup (`local_size_x = 64`, 1 thread per lock) achieves fully coalesced reads/writes. **All active characters simulate in one single Vulkan compute dispatch** (`vkCmdDispatch(ceil(mostLocks / 64), headCount, 1)`).

Immediately afterward, `shaders/hair_keepout.comp` enforces bind-pose-relative capsule clearance (`2.5 mm + coil + clump`) and up to 16 cloth-sheet triangle-grid keep-out volumes (with a $5\ \text{cm}$ soft fade so hair trapped behind thick cloaks never violently snaps), executing in **a few hundredths of a millisecond**.

---

## 6. Real-Time Fiber Shading & Procedural Strand Rasterization

`src/render/RendererHair.cpp` draws hair with **no pre-expanded vertex buffer**: each strand is an instanced `VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP` of $2(\text{segments}+1)$ vertices evaluated procedurally in `shaders/hair_strand.vert` from SSBOs.

- **Marschner / Karis R, TT, TRT Scattering (`shaders/hair_strand.frag`):** Evaluates longitudinal shifted Gaussians (`-2α`, `+α`, `+4α` with per-strand cuticle tilt $\alpha = 0.035 + 0.05(\text{tint}-0.5)\ \text{rad}$), Schlick Fresnel using the chemically derived `f0 = mix(f0_bare, f0_oiled, smoothing)`, Karis chromatic transmission absorption, and an **elliptical facet-glitter modulation** `hairFacetShine(section, dot(face, H)) = 1 + 1.6(1-q)(0.25 + 2|c|^4 - 1)` that averages to unity over a full twist while reproducing the characteristic sparkle of coiled elliptical strands.
- **Wetness, Oil & Grime:** Live sweat, rain, and water immersion (`BodyScene.cpp`, 20-minute drying time constant) darken albedo via $C^{1 + 0.6\,\text{soaked}}$ and boost smoothing to $\max(\text{smoothing}, 0.8\,\text{soaked})$; sebum films darken via $C^{1 + 0.5\,\text{smoothing}}$ and cut roughness by up to $50\%$.
- **Self-Shadowing Without Deep Opacity Maps:** Combines precomputed voxel hair-volume transmittance $\exp(-d / 35\ \text{mm})$, per-lock cross-sectional shading, $5\ \text{cm}$ outward-offset sun cascades, reflection probes, GI bounce, and up to 128 lattice-culled local lights.
- **Sub-Pixel Coverage & Continuous Screen-Space LOD:** Ribbons are width-clamped to $\ge 1.15\ \text{px}$ and stochastically alpha-tested (`hash31` with golden-ratio frame offset) for TAA accumulation. `hairDetailFor` scales active strand count continuously from $3\%$ to $100\%$ of a round-robin shuffled buffer while widening surviving ribbons inversely ($N / N_{\text{drawn}}$) to conserve optical density; shadow cascades cap at `3,000` strands $\times$ `16` segments and cull fine body hair.

---

## 7. Verification, Benchmarks & Architectural Limitations

Every subsystem is verified by deterministic unit tests (`HairMatterTests`, `HairGrownTests`, `ScalpTests`, `HairFibreTests`, `HairGroomTests`, `HairGrowthTests` with Python reference parity, `HairFineTests`, `HairDynamicsTests`, `LashTests`, `BodyTests`) and Vulkan GPU timestamp benchmarks (`tests/gpu/HairGpuCheck.cpp`):

| Workload | Scale | Measured / Enforced Performance | Verification |
|---|---|---|---|
| Offline rod growth (`hairGrowLocks`) | 26,000 hairs / 265 locks | **5.0 s** on 8 CPU cores (~100× vs Python) | `HairGrowthTests` |
| Body hair placement (`layBodyHair`) | 70,000–100,000 adult male hairs | **~65 ms** CPU | `BodyTests` |
| GPU DFTL — Hero character | 20,000 locks × 24 pts (**480k pts**) | **< 2.0 ms / frame** (1 dispatch) | `HairGpuCheck` |
| GPU DFTL — Crowd | 100 heads × 1,000 locks × 24 pts (**2.4M pts**) | **< 4.0 ms / frame** (1 dispatch) | `HairGpuCheck` |
| GPU Keep-Out (`hair_keepout.comp`) | Per-character capsules + cloth sheets | **~0.03–0.05 ms / frame** | `ENGINE.md` |
| CPU ↔ GPU DFTL parity | All control points | **< 0.05 mm** max error, bit-exact replay | `HairGpuCheck` |

### Current Limitations & Future Work
To keep the engineering record transparent, two physical couplings remain open for future extension:
1. **Chemo-mechanical coupling:** Today, chemical state (`water`, disulfide `damage`, sebum film, and fibre `section`) drives **optics, shading, and oil wicking**, but does not yet dynamically modulate Young's modulus, bending/twist stiffness, wet-hair clumping mass, or hydrogen-bond curl memory inside `hair_dynamics.comp`.
2. **Hygrothermal kinetics:** Moisture sorption isotherms, humidity-driven radial swelling, and kinetic heat-styling denaturation (beyond static ignition/autoignition thresholds) are not yet modeled dynamically.

---

## 8. Conclusion

Ragnavoxel demonstrates that first-principles hair chemistry, visible-spectrum melanin transport, endocrine follicular biology, and Kirchhoff/DFTL rod mechanics can coexist inside a real-time Vulkan 1.4 game engine. By deriving optical constants from molecular stoichiometry and consolidating multi-million-point strand simulation into a single SOA-coalesced compute dispatch, the pipeline eliminates artist-authored optical guesswork while scaling seamlessly from hero close-ups to 100-character crowds.
