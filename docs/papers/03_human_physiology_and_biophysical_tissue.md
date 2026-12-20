# Whole-Body Computational Human Physiology and Soft-Tissue Biomechanics: Coupled Cardiopulmonary, Thermoregulatory, Sensory, Volumetric Flesh, and Connectome Architecture

**Ragnavoxel Technical White Paper Series — Paper 03**  
*Engine Subsystems:* `humanity/`, `bio/`, `anim/Flesh*`, `anim/SoftBody`, `shaders/flesh.comp`

---

## Abstract

Interactive digital humans typically stop at skeletal rigging and surface skin shading, leaving internal life—breathing, pulse, sweating, exhaustion, hypoxia, sensory perception, and soft-tissue jiggle—to disconnected animation triggers. We present the **Ragnavoxel Humanity & Biomechanics Architecture**, a whole-body computational physiology engine running in real time inside a C++20/Vulkan 1.4 simulation host. Built from ICRP 89 anthropometric scaling (**206 bones**, **16 organs**, **17 four-layer body segments**, and **25 adipose sites**), the engine integrates 12 coupled physiological subsystems at $\le 2\ \text{s}$ substeps: stoichiometric cellular biochemistry (`Biochem`), Stolwijk/Fiala 68-node bioheat with hypothalamic active thermoregulation (`Heat`), Frank–Starling hemodynamics and Windkessel arterial pulse waveforms (`Circulation`, `Heartbeat`), alveolar gas exchange with Severinghaus–Kelman oxyhaemoglobin dissociation and Rohrer airway mechanics (`Airway`), Pandolf/ACSM metabolic fuel partitioning and Xia–Frey-Law muscle fatigue (`Energy`), and endocrine ageing (`Ageing`). Five sensory modalities—Govardovskii/Curcio retina with Watson–Yellott pupil reflexes, 36-band Kubelka–Munk physical iris optics, Greenwood cochlear tonotopy, 400-receptor olfaction, and Corniani–Saal mechanoreception—transduce physical world fields into neural signals along Hodgkin–Huxley and mammalian nodal myelinated cables (`bio/Nerve`), interfacing directly with a human-scaled **FlyEM male CNS connectome** paced by an 8-slot cardiac clock. Visually, physiological state drives live Beer–Lambert haemoglobin skin perfusion, 24 collapsible subcutaneous veins, Kelly–Lochbaum vocal-tract speech synthesis, and a **7-pass Vulkan compute Neo-Hookean XPBD volumetric flesh solver** (`FleshGpu`) that simulates **200 fleshed characters in ~8 ms** with `< 1 mm` CPU–GPU parity.

---

## 1. Introduction

Authentic autonomous agents and lifelike virtual humans share the same missing foundation: a real body whose survival constraints, sensory limitations, fatigue, thermal comfort, and outward appearance emerge from coupled human biology. Ragnavoxel's `humanity/` and `bio/` libraries treat a character not as a health bar plus a mesh, but as a closed-loop physiological organism:

```mermaid
flowchart TD
    ENV["Physical World<br/>Air, Water, Light, Sound, Odour, Contact"] --> SENS["Biophysical Senses<br/>Retina + Pupil + Ear + Nose + Touch<br/>Hodgkin-Huxley / Nodal Nerve Cables"]
    ENV --> HEAT["68-Node Bioheat & Active Control<br/>17 Segments x 4 Layers + Blood Pool<br/>Sweat, Vasodilation, Shivering"]
    SENS --> BRAIN["Nervous System & Connectome<br/>16 Brain Regions (86B Neurons)<br/>31 Spinal Segments + 8-Slot Heartbeat"]
    BRAIN --> MOT["Motor & Vocal Output<br/>26 Muscle Groups + 3-DOF Arm + Cerebellar CMAC<br/>Kelly-Lochbaum Vocal Tract Speech"]
    MOT --> MET["Energy, Circulation & Airway<br/>ATP Stoichiometry, Frank-Starling, Windkessel<br/>Severinghaus O2, Henderson-Hasselbalch pH"]
    HEAT <--> MET
    MET --> VIS["Live Embodied Rendering<br/>Skin Perfusion + 24 Collapsible Veins<br/>Kubelka-Munk Iris + GPU XPBD Flesh"]
```

---

## 2. Cellular Biochemistry & Stoichiometric Metabolism

`rv::bio::Biochem` (`include/ragnavoxel/bio/Biochem.hpp`, `src/bio/Biochem.cpp`) anchors whole-body physiology in the engine's periodic-element matter library, registering 7 metabolic fuels (`glucose`, `glycogen`, `body_fat` $\text{C}_{51}\text{H}_{98}\text{O}_6$, `body_protein`, `lactic_acid`, `urea`, `ethanol`), 10 ITIS/Fiala tissues (muscle, adipose, skin, cortical/spongy bone, blood, brain, viscera, lung, sweat), and 7 atom-balanced catabolic reactions with explicit ATP yields (`30` ATP/glucose, `31` ATP/glycogen unit, `334.5` ATP/fat, `5` ATP/protein unit, `14` ATP/lactate, `13` ATP/ethanol, `2` ATP/fermented glucose; $\Delta G_{\text{ATP}} = 50\ \text{kJ/mol}$, idle heat $20.5\ \text{kJ/mol}$).

Blood gas transport and acid–base balance follow clinical equations:
- **Severinghaus (1979) + Kelman $\text{O}_2$ Dissociation:**
  $$P_{\text{eff}} = P_{\text{O}_2}\cdot 10^{0.40(\text{pH}-7.4) + 0.024(310.15-T) + 0.06(\log_{10}40 - \log_{10} P_{\text{CO}_2})}, \qquad S_{\text{O}_2} = \left(1 + \frac{23400}{P_{\text{eff}}^3 + 150 P_{\text{eff}}}\right)^{-1}$$
- **Hüfner + Henry Oxygen Content:** $C_{\text{O}_2} = 1.34\times 10^{-3}[\text{Hb}]S_{\text{O}_2} + 0.03\times 10^{-3}P_{\text{O}_2}/133.322$.
- **Henderson–Hasselbalch Acid–Base:** $\text{pH} = 6.1 + \log_{10}\!\left([\text{HCO}_3^-] / (0.0307\,P_{\text{CO}_2,\text{mmHg}})\right)$.
- **Alveolar Gas Equation:** $P_A\text{O}_2 = (P_{\text{atm}} - P_{\text{sat}}(T))F_I\text{O}_2 - P_A\text{CO}_2(F_I\text{O}_2 + (1 - F_I\text{O}_2)/\text{RQ})$.

---

## 3. Coupled Organ Systems (`humanity/Physiology.cpp`)

`buildBody(Person)` scales **206 named bones** (breaking forces/moments), skeletal muscles across 26 action groups (PCSA, fibre length, slow-twitch share), **16 organs**, and **17 body segments** (`Head` through `Foot`) from ICRP 89 anthropometry. Every simulation step (`h ≤ 2.0 s`) integrates 12 coupled passes producing real-time vitals and **26 clinical `Condition` flags**:

### 3.1 68-Node Bioheat & Fiala Active Thermoregulation (`Heat.cpp`)
Each of the 17 segments consists of 4 concentric thermal layers (`Core`, `Muscle`, `Fat`, `Skin`) coupled radially by conduction and perfused by a central arterial/venous blood pool ($(\rho c_p)_b = 1060 \times 3617\ \text{J/(m}^3\cdot\text{K)}$) with dynamic **limb counter-current heat exchange** ($c_i$ up to `0.85` in cold hands/feet):

$$T_{\text{art},i} = T_{\text{blood}} - c_i(T_{\text{blood}} - T_{i,\text{Core}}), \qquad q_{\text{blood},i,l} = (\rho c_p)_b \dot{V}_{i,l}(T_{\text{art},i} - T_{i,l})$$

Surface exchange implements ISO 7933 / Gagge air convection ($h_c = \max(3.1, 10.3 v^{0.6})(P/P_0)^{0.55}$), linearized radiation, wetted clothing `clo` resistance, Lewis-relation evaporative cooling ($h_e = 16.5 \times 10^{-3} h_c P_0/P$, latent heat $2.426\ \text{MJ/kg}$), Boutelier water-immersion convection ($230 + 350\min(v_w/0.5, 1)\ \text{W/(m}^2\cdot\text{K)}$), and Fanger respiratory enthalpy loss. Active autonomic controllers follow **Fiala, Lomas & Stohrer (2001)** hyperbolic-tangent laws driven by hypothalamic error $e_h$, mean skin error $e_s$, and skin cooling rate $\dot{T}_s$—regulating sweating (up to $30(1+0.5\,\text{acclim})\ \text{g/min}$), skin vasodilation/vasoconstriction (up to `7.8 L/min`), and shivering (capped at `350 W`, gated by muscle glycogen, consciousness, alcohol, and hypothermic failure below `28 °C`).

### 3.2 Cardiopulmonary Hemodynamics & Arterial Windkessel (`Circulation.cpp`, `Heartbeat.cpp`, `Airway.cpp`)
- **Systemic Circulation:** Allocates cardiac output across autoregulated cerebral perfusion (defended down to `55 mmHg` hydrostatic head pressure), coronary flow ($\propto \text{HR}\times\text{MAP}$), splanchnic shunting (down to `30%` under sympathetic drive), working muscle, and skin. Venous return obeys a **Frank–Starling filling curve** $\text{clamp}(1 - 0.5\ell - 4.25\ell^2, 0.03, 1.1)$ with orthostatic venous pooling (`15%` standing, `8%` sitting, relieved by the leg muscle pump) and hypothermic bradycardia.
- **Cardiac Cycle & 8-Slot Cognitive Clock (`Heartbeat.cpp`):** Computes Weissler systolic time intervals ($\text{PEP} = 0.131 - 0.0004\,\text{BPM}$, $\text{LVET} = 0.413 - 0.0017\,\text{BPM}$), full **arterial Windkessel pressure waveforms** (ejection upstroke, dicrotic notch at $P_{\text{dia}} + 0.42\,\text{PP}$, dicrotic rebound, exponential diastolic decay), age- and pressure-dependent **aortic/limb pulse wave velocity**, respiratory sinus arrhythmia, baroreceptor systolic bursts, and the **8-slot heartbeat clock** (`kBeatSlots = 8`) that synchronizes embodied cognition.
- **Ventilation & Airway Mechanics (`Airway.cpp`):** Chemoreceptor drive integrates hypercapnic ($P_A\text{CO}_2$), hypoxic ($S_{\text{O}_2}$), and lactic-acidosis inputs alongside Haldane carbon-monoxide kinetics ($220\times$ $\text{O}_2$ affinity, $4.5\ \text{h}$ half-life), nasal Rohrer quadratic airflow resistance $\Delta P = (R_1 + R_2 Q)Q$ with mouth-breathing switch at `35 L/min`, Black–Hyatt inspiratory pressure, condensation breath fog, and esophageal peristalsis (`0.035 m/s` wave, `0.75 s` swallow apnea).

### 3.3 Metabolic Partitioning, Fluids, Fatigue, Trauma & Adipose (`Energy.cpp`, `Adipose.cpp`, `Physiology.cpp`)
- **Fuel Hierarchy:** Pandolf–Givoni–Goldman walking and ACSM running demand feed $\dot{V}_{\text{O}_2}$ on-kinetics ($\tau = 30/\sqrt{\text{fitness}}$), phosphocreatine (`1.15 kJ/kg` muscle), anaerobic glycolysis (inhibited $>12\ \text{mmol/L}$ lactate), hepatic ethanol clearance, ketogenic brain glucose sparing (up to `70%`), Hill-kinetics glucose–insulin regulation, and Hunt gastric emptying.
- **Electrolytes & Fatigue:** Plasma osmolality $290(\text{relNa}/\text{relWater})$ and ADH renal diuresis capture exercise-associated hyponatraemia (`< 130 mmol/L` confusion, `< 108` fatal); skeletal muscle endurance uses the **Xia & Frey-Law 3-compartment fatigue model** ($F = 0.0097\ \text{s}^{-1}$, load-dependent recovery).
- **Trauma & Body Composition:** Henriques thermal burn integral ($3.1\times 10^{98}e^{-75000/T_{\text{skin}}}$) + Parkland plasma weeping, pressure-dependent haemorrhage with cold-impaired clotting, 56-day fracture healing, and **25 anatomical `FatSite` regions** driving visceral dome protrusion, breast volume/ptosis, cellulite septa geometry, and Jackson–Pollock/Siri caliper readback.

---

## 4. Biophysical Sensory Transduction, Nerves, Speech & Connectome

### 4.1 Multi-Compartment Nerve Cables & FlyEM Human Connectome (`bio/Nerve.cpp`, `humanity/Nerves.cpp`, `Connectome.cpp`)
`bio/Nerve.cpp` derives resting potential from ionic concentrations via Nernst and Goldman–Hodgkin–Katz equations and solves full **multi-compartment cable equations** (backward Euler Thomas tridiagonal solver: 240 bare compartments or 26 nodes $\times$ 6 coaxial `16 nm`-period myelin internodes) with **Hodgkin–Huxley (1952)** kinetics for unmyelinated C-fibres and **Chiu–Ritchie–Rogart–Stagg / Sweeney** mammalian nodal $\text{Na}^+$ kinetics ($g_{\text{Na}} = 14{,}450\ \text{S/m}^2$, $V_{\text{rest}} = -80\ \text{mV}$) for myelinated fibres (`AAlpha`–`C`), reporting exact conduction velocity, space/time constants, $\text{Na}^+$ influx, ATP pump cost (`3 Na+/ATP`), and cold conduction block.

`Nerves.cpp` and `Connectome.cpp` assemble **16 human brain regions (~86 billion neurons)**, 31 spinal cord segments (C1–Co1), 12 cranial nerves, and 21 paired peripheral nerves, and map the **FlyEM male CNS v1.0 connectome** (`11,751` cell types, `925,633` signed edges across Eye/Brain/Body) regionally into human brain proportions (~600k scaled copies).

### 4.2 Five Transduced Senses & Physical Vocal Tract
- **Vision & Pupillary Reflex (`Retina.cpp`, `Pupil.cpp`, `bio/Iris.cpp`):** Govardovskii $\alpha/\beta$ visual pigment templates (rods `498 nm`, S/M/L cones `420/534/564 nm`), Curcio/Watson spatial densities, Stiles–Crawford pupil efficiency, Pokorny age lens darkening, Rushton pigment bleaching ODEs, and L−M / S−(L+M)/2 opponent ganglion outputs. Pupil diameter follows **Watson–Yellott / Stanley–Davies** unified kinetics with Link–Stark latency (`0.18–0.5 s`), asymmetric sphincter/dilator time constants (`0.16 s` / `0.50 s`), and 3-sinusoid hippus. The **iris (`bio/Iris.cpp`)** uses **zero painted colour**: a 36-band Kubelka–Munk turbid stack (anterior border eumelanin/pheomelanin/A2E lipochrome, stroma `30 nm` Rayleigh collagen + `1.2 µm` Mie bundles + oxyhaemoglobin, packed melanin epithelium, fundus backing, and senile arcus) overlaid with procedural radial trabeculae, Fuchs' crypts, contraction furrows, and heterochromia rendered into a `1024×1024` sRGB+relief atlas.
- **Hearing (`Ear.cpp`):** Woodworth spherical-head ITD, ear-canal quarter-wave resonance, stapedius-reflex middle-ear oscillator (stiffening up to `9×` above `85 dB SPL`), **Greenwood cochlear tonotopy** $f(x) = 165.4(10^{2.1x} - 0.88)$, ERB masking, ISO 7029 presbycusis, and TTS/PTS noise damage.
- **Olfaction (`Nose.cpp`):** 47 odorants across 15 functional groups (Clausius–Clapeyron + Trouton vapour pressures), 400 olfactory receptors mapped to 30 glomerular zones, mucus diffusion delay, Hill saturation, trigeminal pungency/cooling, and adaptation ($\tau = 45\ \text{s}$).
- **Touch, Proprioception & Balance (`Touch.cpp`, `Motor.cpp`):** Corniani–Saal segmental mechanoreceptors (`48/cm²` head, `38/cm²` hand, `6/cm²` thigh), U-shaped Pacinian vibrotactile threshold (`0.2 µm` at `250 Hz`), thermal/mechanical nociception with cold numbness (`< 8 °C`), Banks muscle spindles, `10 s` semicircular canal cupula dynamics, and a 3-DOF biomechanical arm with CMAC cerebellar reaching control.
- **Physical Vocal-Tract Speech (`Speech.cpp`):** 45-phoneme English G2P + visemes driving a **Kelly–Lochbaum digital waveguide vocal tract** (~40+ mouth sections + coupled nasal branch at $2\times$ sample rate) excited by Rosenberg glottal pulses, aspiration, and place-specific fricative/plosive turbulence calibrated in pascals at `1 m`.

---

## 5. Subcutaneous Veins, Skin Perfusion & GPU Volumetric Flesh

### 5.1 Live Vascular & Optical Skin Coupling (`Veins.cpp`, `HumanScene.cpp`)
Twenty-four named superficial veins (`kVeins`: cephalic, basilic, saphenous, jugular, temporal, etc.) compute hydrostatic column pressure (reduced from `12 kPa` standing to `~3 kPa` by the calf muscle pump), collapsible-tube distension, sympathetic venoconstriction, and Valsalva bulge (`+5 kPa`). Their visible blue-green contrast is derived via 36-band **Kubelka–Munk optical skin remittance** calibrated to Kienle et al. (1996) (`0.87` reflectance at `633 nm` over a `1.5 mm` vein `1 mm` deep), paired with live Beer–Lambert oxy/deoxy/carboxyhaemoglobin skin perfusion tinting and sweat sheen.

### 5.2 7-Pass Vulkan Compute Neo-Hookean XPBD Flesh (`anim/Flesh.cpp`, `FleshGpu.cpp`, `shaders/flesh.comp`)
`fleshRigFromMesh` voxelizes any character mesh into `3 cm` cubes split into 6 conforming Kuhn tetrahedra (separating unjoined adjacent limbs cleanly) and assigns greedy node-disjoint colors (up to 64) for parallel Gauss–Seidel sweeps. Per-vertex adipose thickness `fat` directly softens biomechanical parameters: thicker fat lowers shear modulus $\mu$ (`1.6 → 0.32×`), reduces skeletal pin depth (`1.12 → 0.62×`), and lowers fascia stiffness frequency (`1.45 → 0.5×`).

At runtime, **Macklin & Müller (2021) Stable Neo-Hookean XPBD** executes in 4 substeps per frame relative to each tet's skinned pose (restoring `50%` of linear-blend-skinning joint crush):

$$C_H = \det(\mathbf{F}) - V_{\text{keep}}, \quad \alpha_H = (\lambda V_0)^{-1}, \qquad C_D = \|\mathbf{F}\|_F - \sqrt{3}, \quad \alpha_D = (\mu V_0)^{-1}$$

with bulk modulus $\lambda = 200\ \text{kPa}$, shear modulus $\mu = 4\text{–}24\ \text{kPa}$, fascia follow compliance $(m\omega^2)^{-1}$, gravity tilt/sag, capsule collision, and exponential relative-velocity damping (`20 s^-1`). Displacements embed barycentrically back into mesh rest space over morph targets. On Vulkan, `FleshGpu` executes 7 compute passes (`Begin`, `PoseOf`, `Turn`, `Follow`, `Tets`, `Finish`, `Skin`) with `gl_WorkGroupID.y` indexing characters—simulating **200 fleshed mannequin characters in ~8 ms** on a laptop GPU (`tests/gpu/FleshGpuCheck.cpp`, enforced `< 12.0 ms`, CPU–GPU parity **`< 1 mm`**). Complementary `anim/SoftBody.cpp` simulates XPBD clothing/chains with **wet cloth physics** ($3\times$ weight/limpness, $2.5\times$ damping, $2\ \text{cm}$ capillary body cling).

---

## 6. Verification Summary

All physiological and biomechanical subsystems are verified by deterministic C++ unit tests (`HumanityTests`, `HumanSceneTests`, `BodyTests`, `EyeTests`, `IrisTests`, `NerveTests`, `NervousSystemTests`, `RetinaTests`, `EarTests`, `NoseTests`, `TouchTests`, `SpeechTests`, `ConnectomeTests`, `FleshTests`, `CharacterFleshTests`, `SoftBodyTests`) and Vulkan GPU parity checks (`FleshGpuCheck`), confirming clinical accuracy (e.g., neutral `37.0 °C` core equilibrium, Kienle vein reflectance, Severinghaus $\text{O}_2$ curve, `< 1 mm` CPU–GPU flesh parity, and `~8 ms` for 200 simultaneous fleshed characters).

---

## 7. Conclusion

Ragnavoxel's Humanity architecture bridges clinical physiology, biophysical neuroscience, spectral tissue optics, and multi-character GPU soft-tissue mechanics inside one real-time simulation loop. Beyond grounding visual realism in true biological state—flushing skin, distending veins, reactive pupils, and fat-modulated volumetric flesh—it provides the complete headless sensory-motor physiology required to embody neural minds in genuine human-scale bodily experience.
