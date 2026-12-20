# Periodic-Element Matter, Real-Fluid Thermodynamics, Electromagnetism, and First-Principles PBR Rendering in Ragnavoxel

**Ragnavoxel Technical White Paper Series — Paper 01**  
*Engine Subsystems:* `matter/`, `thermo/`, `quantum/`, `fluid/`, `material/`, `shaders/matter.glsl`, `shaders/quad_shade.glsl`, `shaders/actor_shade.glsl`

---

## Abstract

Game engines conventionally treat materials as static visual presets—collections of albedo, roughness, and metallic textures divorced from the physical composition of the objects they represent. We present the **Ragnavoxel Matter & Thermofluids Pipeline**, a unified C++20/Vulkan 1.4 simulation architecture built upward from the **118-element periodic table** (`H` through `Og`) and **252 stoichiometrically resolved substances**. A recursive-descent chemical formula parser derives molar mass, Kopp/Dulong–Petit heat capacity, Reuss mechanical moduli, Lichtenecker/Archie electrical conductivity, Maxwell–Garnett ferromagnetism, and Hess's-law enthalpies across arbitrary mixtures and **30 atom-balanced chemical reactions**. For real-fluid engineering networks, Ragnavoxel couples **CoolProp 8.1 Helmholtz Equations of State (HEOS)** onto disk-cached, dome-conforming cubic tables (`< 30 µs` per flash, `> 20×` faster than live HEOS) alongside GPU HLLC compressible Euler (`~80×` GPU speedup) and MLS-MPM/MAC fluid solvers. World-space matter cells wake sparsely at brick resolution ($8^3$ microvoxels) to integrate conduction, air-gap radiation, combustion, corrosion, phase-change latent heat, thermal shock, steam spalling, and Kirchhoff voxel circuits. Crucially, live physical state streams directly into the **Vulkan 1.4 PBR renderer** via a lock-free persistently mapped GPU hash table (`MatterCells`, binding 33), dynamically driving Planck blackbody incandescence, steel oxide temper interference films, wetness darkening, frost, soot char, molten specular gloss, and rust/verdigris metallic stripping—without authoring separate damaged or heated texture sets.

---

## 1. Introduction

When a wooden beam catches fire in rain, a wet brick explodes from trapped steam, an iron billet glows under induction heating, or a refrigerant flashes across an expansion valve, the visual result and the mechanical/thermal behaviour are expressions of the same underlying chemistry and thermodynamics. Ragnavoxel eliminates the divide between gameplay physics and physically based rendering (PBR) by elevating **elemental composition and thermodynamic state** to the engine's single source of truth:

```mermaid
flowchart TD
    E["118-Element Periodic Table<br/>Elements.cpp + Formula.cpp"] --> S["252 Substances & Mixtures<br/>Substance.cpp + StandardMatter.cpp"]
    S --> R["30 Atom-Balanced Reactions<br/>Hess Enthalpy + Arrhenius"]
    S --> T["Real Fluids & Networks<br/>CoolProp 8.1 HEOS -> TabulatedFluid<br/>Implicit Newton-LU + HLLC/MPM/MAC"]
    S --> EM["Electromagnetism & Circuits<br/>Archie / Curie / Steinmetz<br/>Jacobi-PCG Voxel Joule Heating"]
    R --> C["Sparse Brick-Cell ECS<br/>Cells.cpp (up to 60k active)<br/>Heat, Wet, Burn, Melt, Corrode, Shock"]
    EM --> C
    C --> V["Voxel World Write-Back<br/>VoxelMatter.cpp -> FaceParams Baked Rest"]
    C --> G["GPU Hash Table SSBO (Binding 33)<br/>4 u32/cell, 8-probe open addressing"]
    V --> PBR["Vulkan 1.4 PBR Pipeline<br/>quad_shade.glsl / actor_shade.glsl / matter.glsl<br/>Planck Glow, Temper Film, Wet, Frost, Char, Rust, Melt"]
    G --> PBR
```

---

## 2. Periodic Table, Formula Stoichiometry & Substance Mixtures

### 2.1 All 118 Elements and Atomic Properties
`rv::matter::Elements` (`include/ragnavoxel/matter/Elements.hpp`, `src/matter/Elements.cpp`) tabulates all `kElements = 118` elements (`Z = 1..118`) from CRC Handbook / IUPAC SI data across 15 fields (`number`, `symbol`, `name`, atomic `mass`, `group`, `period`, `ElementKind` across 11 chemical families, STP `Phase ∈ {Solid, Liquid, Gas}`, `density`, `melt`, `boil`, specific `heat`, thermal `conductivity`, Pauling `electronegativity`, and common `oxidation` state). An auxiliary CRC table (`elementElectric`) provides room-temperature electrical `resistivity`, temperature coefficient `tempco`, low-field relative magnetic `permeability` (Fe $= 5000$, Ni $= 600$, Co $= 250$, Gd $= 30$), and Curie temperature $T_C$ (Fe $= 1043\ \text{K}$, Co $= 1388\ \text{K}$, Ni $= 627\ \text{K}$, Gd $= 292\ \text{K}$).

### 2.2 Recursive-Descent Chemical Formula Parser
`parseFormula()` (`src/matter/Formula.cpp`) compiles chemical notation into a $Z$-sorted `Composition` vector, supporting longest-symbol disambiguation (`Co` vs. `CO`), nested parentheses/brackets (`Cu2CO3(OH)2`), non-stoichiometric decimals (`Fe0.95O`), and crystalline hydrates (`CaSO4·2H2O`, `CaSO4.0.5H2O`). From any parsed `Composition`, Kopp's / Dulong–Petit atomic heat capacity is derived automatically:

$$c_p = \frac{3 R \, N_{\text{atoms}}}{M \times 10^{-3}}\quad \text{J/(kg}\cdot\text{K)}, \qquad R = 8.314462\ \text{J/(mol}\cdot\text{K)}$$

### 2.3 Hierarchical Substance Library & Mixture Laws
`SubstanceLibrary` (`src/matter/Substance.cpp`, `src/matter/StandardMatter.cpp`) defines **252 unique substances** across 17 `SubstanceClass` categories (85 measured elements, 38 minerals, 18 fluids/organics, 61 rocks/soils/metals/ceramics/woods/residues, and 50 engineering alloys/polymers/automotive fluids, overlaid with worked-metal, electrical, and 8-band acoustic tables).

Composite materials (such as granite, concrete, steel, wood, or wet soil) are specified by mass-fraction DAGs (`Substance::mix`) and resolved recursively into pore-free solid volume fractions $v_i = (w_i/\rho_{s,i}) / \sum_j (w_j/\rho_{s,j})$ with porosity $\phi$:

| Derived Property | Mixing / Physical Law |
|---|---|
| Bulk density | $\rho = (1 - \phi)\left(\sum w_i / \rho_{s,i}\right)^{-1}$ (ideal gas fallback for gases) |
| Specific heat | $c_p = \sum w_i c_{p,i}$ (Kopp's law fallback for unmeasured solids) |
| Thermal conductivity | $k = \exp\!\left(\sum v_i \ln k_i\right)(1 - \phi)^2$ (geometric mean + pore penalty) |
| Mechanical moduli ($E, \sigma_c, \sigma_t$) | Reuss series weakest-link: $X = \left(\sum v_i / X_i\right)^{-1}$ |
| Ductile flow stress | Hollomon law: $\sigma(\varepsilon_p) = \min\!\left(\sigma_u,\; \sigma_y(1 + \varepsilon_p/\varepsilon_0)^n\right)$ |
| Electrical resistivity & permittivity | Lichtenecker + Archie dry pore: $\rho_e = \exp(\sum v_i \ln \rho_{e,i}) / \max(1-\phi, 0.05)^2$ |
| Ferromagnetic inclusions | Maxwell–Garnett: $\mu_r = 1 + \frac{3 f(\mu_f - 1)}{\mu_f + 2 - f(\mu_f - 1)}$ |
| Acoustic loss factor | $\eta = \exp(\sum v_i \ln \eta_i / \sum v_i)(1 + 4\phi)$ |

Porous building insulants (`matter/Insulation.cpp`, 20 ASHRAE Ch. 26 materials) further add Bankvall–Verschoor radiative/gas/solid conductivity $k_{\text{dry}}(\rho, T) = k_g(T/297.15)^{0.8} + k_s\rho + (k_r/\rho)(T/297.15)^3$, van Wyk fibre compression $P = K((h_0/h)^3 - 1)$, moisture degradation, and the 4-class VTT mould growth model.

---

## 3. Thermodynamics, Chemical Kinetics & Real-Fluid Engineering

### 3.1 Sparse Brick-Cell Multiphysics & 30 Balanced Reactions
In world space (`src/matter/Cells.cpp`, `src/matter/Thermo.cpp`, `src/matter/Reaction.cpp`), matter operates on **sparse ECS brick cells** ($8^3$ microvoxels = $0.125\ \text{m}$ default edge, up to `60,000` active cells). Quiet cells sleep and despawn after `20 s` once $|T - T_{\text{air}}| < 5\ \text{K}$, waking neighbours dynamically whenever conduction ($T > T_{\text{air}} + 40\ \text{K}$) or air-gap radiation ($T > 180\ ^\circ\text{C}$) crosses a boundary.

Each fixed step (`0.25 s` default) runs a 15-stage deterministic ECS schedule:
- **Heat & Moisture:** Harmonic 6-face conduction $G_{AB} = \frac{2k_A k_B}{k_A + k_B}\Delta x$, convective film $h_c = 5.7 + 3.8 v_{\text{wind}}$, Stefan–Boltzmann radiation ($\sigma = 5.670374 \times 10^{-8}\ \text{W/(m}^2\text{K}^4)$) including multi-cell air-gap radiation, Alduchov–Eskridge Magnus saturation pressure, Lewis-analogy evaporation, barometric altitude boiling via Clausius–Clapeyron, and latent heat of water fusion ($334\ \text{kJ/kg}$), vaporization ($2.257\ \text{MJ/kg}$), and solid melting (`melt` solidus $\to$ `liquidus`).
- **Thermal Shock & Steam Spalling:** Combines restrained thermal stress $\sigma_{\text{th}} = E \alpha |\Delta T|$ against temperature-softened tensile strength with trapped pore-steam overpressure $P_{\text{pore}} = \max(P_v(T) - P_{\text{air}}, 0)(1 - 5\phi)S_w$, cracking bricks whenever $|\Delta T|/(\Delta T_{\text{shock}} s_{\text{kept}}) + P_{\text{pore}}/(\sigma_t s_{\text{kept}}) > 1$.
- **30 Stoichiometrically Verified Reactions:** Covers combustion (`C, CO, H2, CH4, S, cellulose`), calcination/firing (limestone $\to$ quicklime absorbing heat near $900\ ^\circ\text{C}$, plaster, clay), hydration/setting (exothermic lime slaking, carbonation), wet corrosion (rust `4 Fe + 3 O2 + 2 H2O -> 4 FeOOH`, verdigris, pyrite), hot oxidation scaling, and ore smelting. Every reaction is checked for elemental conservation across all 118 elements ($< 0.2\%$ tolerance), derives reaction enthalpy $\Delta H_{\text{rxn}}$ strictly by Hess's Law, and advances via Arrhenius kinetics $r(T) = A e^{-E_a / RT}$. Elemental combustion (`burning`, `flameTemperature`) computes adiabatic flame temperatures directly from C/H/O/N/S stoichiometry.

### 3.2 Real-Fluid Helmholtz EOS, Tabulated Flashes & Implicit Networks
For HVAC, refrigeration, steam, and internal combustion machinery (`src/thermo/`), Ragnavoxel implements double-precision (`f64`) thermodynamic solvers:
- **Ideal Gases (`IdealGas.cpp`):** 9 GRI-Mech 3.0 species (`N2, O2, Ar, He, H2, H2O, CO2, CO, CH4`) + air using NASA 7-coefficient polynomials ($200\text{–}6000\ \text{K}$) and safeguarded Newton temperature inversion (`tol = 1e-12`).
- **CoolProp 8.1 HEOS (`RealFluid.cpp`):** Wraps vendored CoolProp (`AbstractState::factory("HEOS", ...)`) across 24 named refrigerants/fluids including zeotropic A2L blend `R454B` (`R32[0.82934]&R1234yf[0.17066]`), two-phase homogeneous mixing, and Wood's two-phase speed of sound.
- **Dome-Conforming Tabulated Fluids (`TabulatedFluid.cpp`):** Pre-solves ~70k CoolProp states in parallel onto dome-conforming grids (`800` saturation points, `260×120` vapour, `260×60` liquid, `120×200` supercritical, with 3D Ising $\beta = 0.325$ / Cailletet–Mathias near-critical continuation) cached to disk. Runtime inverse flashes (`tp`, `rhou`, `ph`, `ps`) use Catmull–Rom/Hermite cubic interpolation and Illinois bracketed secant—running **`> 20×` faster than live HEOS (`< 30 µs` per `rhou` flash)** with loop accuracy within `0.5%` and zero runtime CoolProp calls.
- **Implicit Thermofluid Network (`Network.cpp`):** Couples volumes, pipes (Colebrook–White friction, column inertia), valves/orifices (Saint-Venant choked gas, IEC 60534 flashing liquid, Leung $\omega$-method two-phase choking), and heat-exchanger walls (Dittus–Boelter, Shah 1979 condensation, Gungor–Winterton 1987 boiling, effectiveness-NTU) solved via fully implicit backward Euler Newton–LU with graph-colored grouped Jacobians and quasi-Newton reuse.
- **3D Continuum Fluid Solvers (`src/fluid/`):** GPU HLLC compressible Euler (`CompressibleGpu`: $5\ \text{cm}$ 55k-cell room in **18.6 ms GPU vs. 1.5 s CPU, ~80× speedup**; Sod tube within $4\times 10^{-5}$ of CPU), Eulerian MAC smoke/fire (`GasGpu`: $128^3$ / 2.1M cells in **~5.5 ms/frame** on RTX 4080 Laptop), and MLS-MPM (`MpmGpu`: water, Stomakhin snow, Drucker–Prager sand, neo-Hookean jelly with 64-bit fixed-point atomic determinism).

---

## 4. Electromagnetism, Voxel Circuits & Dielectric Spectral Optics

`src/matter/Electric.cpp` and `src/quantum/Electromagnetism.cpp` couple electrical and magnetic physics directly to matter state:
- **Resistivity & Permeability:** Bloch–Grüneisen linear metal resistivity (doubling across $T_{\text{melt}}$), Arrhenius insulator conduction at high $T$, Archie's law pore-water conductivity $\sigma = \sigma_{\text{dry}} + \phi^2 S^2 / 50$, Curie demagnetization $\mu_r(T) = 1 + (\mu_0 - 1)(1 - T/T_C)^{0.36}$, and Paschen gas breakdown scaling.
- **Fields & Induction:** Exact circular-loop magnetic fields via arithmetic–geometric mean elliptic integrals $K(m), E(m)$, skin depth $\delta = \sqrt{2/(\omega\mu_r\mu_0\sigma)}$, eddy-current braking and heating + Steinmetz hysteresis $P_{\text{hyst}} \propto f B^{1.6} V$, energy-conserving Rodrigues Lorentz rotation, and lightning strike attraction toward metallic/wet conductors.
- **Kirchhoff Voxel Circuits (`EmScene.cpp`):** Flood-fills conductive cells ($\rho \le 10^6\ \Omega\cdot\text{m}$, up to 20k cells), solves nodal voltages via warm-started **Jacobi-preconditioned Conjugate Gradient** (`tol = 1e-10`), and injects Joule heating $\frac{1}{2} G (\Delta V)^2 \Delta t$ directly back into `matter::heatBy`.
- **First-Principles Dielectric & Turbid-Media Optics (`quantum/Optics.cpp`):** Computes 36-band (380–730 nm) CIE D65 spectral colours, Lorentz–Lorenz refractive indices from Eisenlohr–Vogel atomic molar refractions, exact unpolarised Fresnel and incoherent multi-bounce clearcoat reflectance, van de Hulst anomalous-diffraction grain scattering with Percus–Yevick structure factors, and stacked two-stream Kubelka–Munk turbid layers (powering hair, iris, and subcutaneous vein rendering). *(Note: metallic dispersion uses glTF metallic-roughness PBR rather than a Drude complex-IOR solver.)*

---

## 5. Bridging Live Matter State to the Vulkan 1.4 PBR Pipeline

To keep rendering fast while letting tens of thousands of voxel bricks burn, wet, rust, freeze, and glow in real time, Ragnavoxel splits matter-to-PBR coupling into **persistent baked rest state** and a **lock-free live GPU hash table**:

1. **Baked Rest State (`VoxelMatter.cpp` $\to$ `FaceParams`):** When active cells settle, charred fraction, altered fraction (rust/verdigris/quicklime), and `sqrt(coat)` RGB332 tint are packed into `FaceParams::reserved[0..2]` and shaded inside the cached deferred surface pass (`surfaceQuad` in `shaders/quad_shade.glsl`) using 3D world-space value noise so corrosion and char read as organic surface patches.
2. **Live Dynamic GPU Hash Table (`Cells.cpp::showSystem` $\to$ `MatterCells` SSBO binding 33):** Every frame, visually active cells are packed into a persistently host-mapped power-of-two open-addressed table (**4 `u32` / 16 bytes per cell**: relative `(x, y, z)`, molten `u8`, `kelvin × 8` `u16`, `wet`, `frost`, `char`, `altered`, and `RGB565` coat tint; payload written before header to prevent torn reads). Both C++ and `shaders/matter.glsl` use identical spatial hashing (`((x*73856093u) ^ (y*19349663u) ^ (z*83492791u)) & mask`, max 8 linear probes).
3. **Per-Pixel PBR Modulation (`lightQuad` & `shaders/matter.glsl`):** Bypassing the static surface cache, `matterAt()` bilinearly filters the $2 \times 2$ cells across each face plane and applies physical surface transformations before GGX/Smith-Joint/Schlick BRDF evaluation:
   - **Corrosion / Alteration:** Blends albedo toward reaction product coat (`rust`, `verdigris`, `quicklime`), drives roughness toward `0.92`, and strips metallic reflectance (`metallic *= 1.0 - altered`).
   - **Char / Soot:** Darkens albedo toward `0.012` carbon soot and drives roughness to `0.95`.
   - **Wetness:** Darkens porous diffuse albedo by `1 - 0.45 * wet` and sharpens specular roughness by `1 - 0.60 * wet`.
   - **Frost & Melting:** Blends frost toward icy `(0.80, 0.86, 0.92)` at roughness `0.70`, while molten surfaces drop roughness to `0.12`.
   - **Planck Blackbody Incandescence:** Above the Draper point ($798\ \text{K}$), evaluates Planck spectral radiance at $\lambda = (610, 550, 465)\ \text{nm}$ (`c_2 = 1.438777e-2 m·K`), luminance-compressed via $L^{0.6}/L$ for HDR bloom. Dynamic metallic actors (`shaders/actor_shade.glsl::hotMetalGlow`) additionally render an **8-stop steel oxide temper interference film** ($190\ ^\circ\text{C}$ straw $\to$ $360\ ^\circ\text{C}$ blue-grey) and forge scale darkening.
4. **Translucent Liquids & Glass:** MPM liquid splats (`shaders/fluid_composite.frag`) reconstruct bilateral-smoothed depth, screen-space refraction, Beer–Lambert depth absorption, and $F_0 = 0.02$ Fresnel; translucent glass actors (`actor_shade.glsl`) use Snell path-length Beer–Lambert transmission with dual-source blending.

---

## 6. Verification & Performance Summary

The pipeline is verified across 100+ automated CPU and GPU test cases (`MatterTests`, `MatterCellTests`, `MatterElectricTests`, `MatterInsulationTests`, `VoxelMatterTests`, `ThermoTests`, `TabulatedFluidTests`, `ThermoNetworkTests`, `QuantumEmTests`, `QuantumFieldsTests`, `QuantumNBodyTests`, and GPU parity checks `ragnavoxel_mpm_gpu_check`, `ragnavoxel_gas_gpu_check`, `ragnavoxel_compressible_gpu_check`):

| Subsystem | Workload / Benchmark | Measured Result (RTX 4080 Laptop) |
|---|---|---|
| Tabulated HEOS (`TabulatedFluid`) | Inverse `rhou` flash vs. CoolProp 8.1 | **`< 30 µs`** (**`> 20×`** faster than HEOS; loop error `< 0.5%`) |
| Compressible Euler (`CompressibleGpu`) | 55,296 cells ($5\ \text{cm}$), 543 substeps | **18.6 ms GPU** vs. 1.5 s CPU (**~80×** speedup; Sod err `4e-5`) |
| Eulerian Smoke/Fire (`GasGpu`) | $128^3$ grid (2,097,152 cells) | **~5.5 ms / frame** |
| Headless CPU Scenes | `functional_samples` / `village_green` | **0.023 ms** / **0.075 ms** median step |
| Full Game Frame (`meadow_walk`) | Terrain + PBR + live matter + post | **21.96 ms** (45.6 FPS; post `0.36 ms`) |

---

## 7. Conclusion

By unifying periodic-element stoichiometry, Hess/Arrhenius reaction networks, CoolProp-backed tabulated real fluids, Kirchhoff voxel electromagnetism, and lock-free GPU hash-table PBR shading, Ragnavoxel enables emergent physical phenomena—steam-spalling masonry, exothermic lime slaking, induction-heated glowing steel with oxide temper films, and rain-quenched fires—to arise directly from chemistry and thermodynamics rather than scripted visual tricks.
