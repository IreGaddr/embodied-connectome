# Embodied Connectome

**Can a language model wired on a real nervous system compete with a Transformer?**

The Embodied Connectome is a neural network whose layout is taken from the traced nervous
system of the male fruit fly (FlyEM male CNS v1.0: 11,751 cell types, 925,633 typed
connections), scaled up toward human cortical geometry. Its cells have living conductance
membranes, an ephaptic field couples them through 3D space, and the fly's own learning
centre, the mushroom body, gives it a pattern recognition and discrimination circuit. It
predicts text a level of concepts at a time (Next-Concept Modeling) and can be embodied in a
simulated body that it learns to move.

This repository trains it on FineWeb-Edu, trains a Transformer baseline of the same size on the
same data, and benchmarks both head to head on compression, pattern recognition,
discrimination, reasoning and creativity. Everything runs on a single laptop: an RTX 4080
Laptop GPU with 12 GB and 32 GB of RAM, streaming its data, one heavy job at a time.

The Embodied Connectome is also the mind of the people in the games LostVale and HVAC Empire,
built on the [Ragnavoxel engine](#ragnavoxel).

## Results so far

From [`results/report.md`](results/report.md) (bits/byte: lower is better; tasks: accuracy):

| Model | Params | Tokens | Bits/byte | Pattern | Discrimination | Reasoning |
|---|---|---|---|---|---|---|
| Embodied Connectome v3 + NCM polish (human-scaled) | 308 M | 129 M | 1.279 | 57.0 % | 73.2 % | 37.4 % |
| Transformer baseline, matched tokens | 219 M | 133 M | 1.242 | 60.1 % | 76.4 % | 38.3 % |
| SmolLM2-135M (reference, 2 T tokens) | 135 M | 2 T | 0.904 | 84.9 % | 87.5 % | 52.6 % |

At matched training data the connectome comes within 3 % of the Transformer's compression and
within about three points on every task, from a tiny fraction of the open models' data. The
report also holds the ablations (what the living membranes, the human geometry, the ephaptic
field and the body each add) and the embodied results.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest -q tests
```

The fly connectome and wiring plan ship in `data/plan/`. Everything else is built or streamed
locally:

```bash
python -m ec.geometry build-human      # 3D human-scaled geometry -> data/plan/human_geometry.npz
python -m ec.train_codec --help        # the concept codec (tokenizer of thoughts)
python -m ec.train_mind --help         # the Embodied Connectome
python -m ec.train_transformer --help  # the Transformer baseline
python -m ec.bench.run --help          # the benchmark
python -m ec.report                    # results/report.md from results/ and the runs
```

`scripts/train_v2.sh` runs the whole pipeline end to end (tests, codec, training, benchmark),
and `scripts/watchdog.py` stops a run whose loss diverges or that hangs. The embodied lessons
(`data/lessons/*.rvml`) are recorded from the Ragnavoxel engine and are not included here.

## Papers

The [`docs/papers/`](docs/papers/) folder holds the technical white papers.
[Paper 05, *Embodied Connectome*](docs/papers/05_embodied_connectome.md), covers this
repository's architecture, the ablation study and the head-to-head results. Papers 01 to 04
cover the Ragnavoxel systems the mind lives in: periodic-element matter and physically based
rendering, chemically modelled hair, whole-body human physiology and soft tissue, and physical
audio with the Vulkan 1.4 renderer.

## Ragnavoxel

The Embodied Connectome's body, senses and world come from
**[Ragnavoxel](https://gaddrgames.com/ragnavoxel/)**, a modern C++20 game engine on Vulkan 1.4
by Gaddr Games. It streams microvoxel worlds of continental scale (1.5 cm voxels out to the
horizon) on an archetype ECS with AoSoA memory, GPU-driven rendering and Jolt physics, and it
simulates people down to their tissue, physiology and nerves. The open-world game LostVale, a
true-scale archipelago over a thousand kilometres across, runs on it today, and its people
think with this connectome (`humanity/Connectome`, `humanity/Mind`). Its only fee is a flat
1.987 % royalty on gross revenue, with no seats and no tiers.

Get the engine and its docs at **[gaddrgames.com/ragnavoxel](https://gaddrgames.com/ragnavoxel/)**.

## What is where

| Path | What it is |
| --- | --- |
| `ec/plan.py` | The wiring plan and the connectome's names (which kinds make the mushroom body) |
| `ec/connectome.py` | The brain's synaptic hops on the plan: signed synapses, the amines' tuning, the language share, columns attending to columns |
| `ec/pattern.py` | **The pattern synapse set**: Kenyon cells, APL, MBON, DAN; `PatternSynapses`, a person's set |
| `ec/codec.py` | The tokenizer of thoughts: 24 word pieces as seven levels of codes (1, 2, 3, 4, 6, 8, 12) |
| `ec/mind.py` | The Embodied Connectome as a mind of a corpus: memory, heard and thought columns; taught a stretch at once, run a level at a time |
| `ec/teach.py` | Stretches made into lessons, with the near misses rationale learns from |
| `ec/transformer.py` | The traditional LLM it is measured against |
| `ec/data.py`, `ec/run.py` | The corpus (FineWeb-Edu, streamed), batches, schedules, the cost of a run (GPU hours, energy from the card's meter, executed FLOPs) |
| `ec/train_codec.py`, `ec/train_mind.py`, `ec/train_transformer.py` | The trainers (resumable; snapshots to branch shorter runs' decay from) |
| `ec/bench/` | The benchmark: tasks, scorers, generation, creativity, the runner |
| `ec/report.py` | Builds the report from `results/` and the runs' logs |
| `tests/` | What the mind must hold to (`pytest tests`) |
| `data/plan/` | The wiring plan and connectome (CC BY 4.0, see its LICENSE.txt) |
| `docs/papers/` | The technical white papers (paper 05 is this model) |

## The pattern synapse set

The fly learns in one place. About two thousand Kenyon cells a side each reach six or seven
claws onto the fibres of projection cells; a Kenyon cell fires only when several claws are
driven together, so each answers a conjunction, a pattern. One cell, APL, takes in all their
output and quiets them all back: whatever comes in, only the strongest twentieth fire. Two
moments that share most of their input still fire different few cells (pattern separation:
discrimination), and the same moment always fires the same ones (recognition). Output cells
(MBON) read compartments of the Kenyon cells' fibres and say how good or bad the moment is;
dopamine cells (PAM, PPL1, PPL2) turn each compartment up or down.

Here every brain column at chosen hops grows that circuit at a density of the fly's own:

- **Kenyon cells**: `density` x the fly's 4,064 (16x: 65,024 cells a column), each of one of
  the 15 KC types in the fly's proportions, with `claws` claws on distinct kinds drawn from
  the kinds that type hears from in the plan, weighted by their synapses onto it.
- **APL**: only the `winners` share (5 %) of a column's held cells fire, each by how far it
  clears the next cell's drive.
- **MBON**: every Kenyon cell has a synapse onto each output kind (the MBON kinds and the
  1,298 kinds they reach); what fired goes on through the plan's own connections next hop.
- **DAN**: the dopamine kinds' rates gate each output compartment.

A person's set (`PatternSynapses`, plain data like the game's `MindSynapses`): density, claws,
winners, the share of cells they hold (drawn along the bell curve like the game's `cells`),
creativity and rationale. Training mixes the whole set with people's smaller ones so one set
of strengths serves everyone, and a larger share holds every smaller one's.

**Rationale** is discrimination made a judgement: the finest thought columns' MBON kinds are
read as a valence, how well a whole candidate thought held in mind fits what came before. It is
taught beside the language on near misses that come in as extra groups of each stretch: another
thought, the true thought with its finer concepts swapped, the true words with a few changed.

**Creativity** is APL's grip loosened while imagining: noise in the Kenyon cells' drive before
the winners are chosen, so patterns past the obvious ones fire. Rationale weighs those
candidates against the conventional thought and takes a breach only when its valence wins by a
margin that shrinks as creativity grows: a rule broken on purpose, for what it wins, as
`humanity/Reasoning.hpp` has it for chess.

## Data and credit

The connectome in `data/plan/` is derived from the male CNS connectome v1.0 of the FlyEM Project
at HHMI's Janelia Research Campus and collaborators (S. Berg et al., "Sexual dimorphism in the
complete connectome of the Drosophila male central nervous system", bioRxiv 2025), used under
CC BY 4.0; see [`data/plan/LICENSE.txt`](data/plan/LICENSE.txt) for what was changed. Text
comes from FineWeb-Edu, streamed from Hugging Face.

## License

The code is licensed under the [Apache License 2.0](LICENSE). The connectome data in
`data/plan/` keeps its own CC BY 4.0 licence.
