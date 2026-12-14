# Embodied Connectome

The Embodied Connectome is the mind of Humanity's people (LostVale and HVAC Empire,
`ragnavoxel/include/ragnavoxel/humanity/Mind.hpp`): a network laid out on the male fruit fly's
traced nervous system (FlyEM male CNS v1.0: 11,751 kinds of nerve cell, 925,633 connections),
predicting the next thought a level of concepts at a time (Next-Concept Modeling). This
project tests one hypothesis about it:

> Can an Embodied Connectome outperform a traditional LLM?

and grows for the test the synapse set it lacked: **pattern recognition and discrimination,
for creativity and rationale**, on the fly's own learning centre, the mushroom body.

Everything trains and runs on one laptop (an RTX 4080 Laptop GPU with 12 GB, 32 GB of RAM),
streaming its data, one heavy job at a time.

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
