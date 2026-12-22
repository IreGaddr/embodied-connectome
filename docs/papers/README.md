# Ragnavoxel Technical White Papers

Paper 05 describes the model in this repository. Papers 01 to 04 describe the [Ragnavoxel engine](https://gaddrgames.com/ragnavoxel/) systems it is embodied in: the body, tissue, physiology and world its lives are recorded from. Code paths outside `ec/` refer to the Ragnavoxel source, which ships with the engine.

A collection of technical white papers documenting the first-principles physics, computational biology, acoustic synthesis, and Vulkan 1.4 rendering subsystems of the **Ragnavoxel** engine. Every equation, data structure, shader binding, and performance benchmark in these papers is verified directly against the C++20/GLSL implementation and automated test suites.

| # | Paper | Primary Subsystems |
|---|---|---|
| **01** | [Periodic-Element Matter, Real-Fluid Thermodynamics, Electromagnetism, and First-Principles PBR Rendering](01_periodic_matter_to_pbr.md) | `matter/`, `thermo/`, `quantum/`, `fluid/`, `material/`, `shaders/matter.glsl`, `quad_shade.glsl` |
| **02** | [Chemically and Biologically Modeled Human Hair in Real Time](02_chemical_hair_simulation.md) | `bio/Hair`, `quantum/Optics`, `humanity/Scalp`, `humanity/Ageing`, `humanity/BodyHair`, `anim/Hair*`, `shaders/hair_*` |
| **03** | [Whole-Body Computational Human Physiology and Soft-Tissue Biomechanics](03_human_physiology_and_biophysical_tissue.md) | `humanity/`, `bio/`, `anim/Flesh*`, `anim/SoftBody`, `shaders/flesh.comp` |
| **04** | [First-Principles Physical Audio Synthesis, Ray-Traced Acoustics, and the Ragnavoxel Vulkan 1.4 Rendering Architecture](04_physical_audio_and_vulkan_rendering.md) | `audio/`, `render/`, `rt/`, `neural/`, `voxel/`, `texture/` |
| **05** | [Embodied Connectome: Scaling the FlyEM Connectome to Human Cranial Geometry with Next-Concept Modeling and Headless Physiological Embodiment](05_embodied_connectome.md) | `embodiedconnectome/`, `humanity/Connectome`, `humanity/Mind*` |
| **06** | [Scaling a Biological Embodied Connectome to Grandmaster Chess on a Single Consumer GPU](06_grandmaster_chess_connectome.md) | `ec/chess_connectome.py`, `vk_chess/`, `humanity/ChessScene`, `wyrdchess/` |
