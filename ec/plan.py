"""The fly's wiring plan, read for the Embodied Connectome.

Two files describe it (both made in LostVale, tools/mind/build_connectome.py and `rvmind plan`):

  fly_connectome.rvcn  the male fruit fly's central nervous system summed by cell type (FlyEM male
                       CNS v1.0, CC BY 4.0): 11,751 kinds of nerve cell, each with its name,
                       superclass, class, transmitter and neuron count, and the synapse counts of
                       the 925,633 kind-to-kind connections of ten synapses or more;
  plan.rvmp            the same kinds as the engine's mind lays them out: each kind's part (eye,
                       brain, body), role, the part its fibre runs to and its effect (excites,
                       quiets, tunes, unknown), and the connections again.

The kinds are in the same order in both. The plan gives the network its layout; the connectome's
names say which kinds make the mushroom body (Kenyon cells, their olfactory and visual projection
inputs, the APL cell that quiets them all, the output cells and the dopamine cells that teach
them), which the pattern synapse set (ec/pattern.py) is grown on.
"""
import struct
from dataclasses import dataclass

import numpy as np

EYE, BRAIN, BODY = 0, 1, 2
PART_NAMES = ("eye", "brain", "body")
SIGHT, SMELL, TASTE, HEARING, TOUCH, LIMB, WARMTH, OTHER, INNER, PROJECTION, MOTOR, GLAND = range(12)
EXCITES, QUIETS, TUNES, UNKNOWN = range(4)
TRANSMITTER_NAMES = ("unknown", "acetylcholine", "glutamate", "gaba", "histamine", "dopamine", "serotonin", "octopamine")


@dataclass
class Kind:
    name: str
    superclass: str
    cls: str
    subclass: str
    region: str
    transmitter: int
    side: int
    neurons: int
    synapses_in: int
    synapses_out: int


def read_connectome(path):
    data = open(path, "rb").read()
    if data[:4] != b"RVCN":
        raise ValueError(f"{path} is not a connectome file (RVCN)")
    version, types, edges, nstrings = struct.unpack_from("<IIII", data, 4)
    if version != 1:
        raise ValueError(f"{path}: connectome version {version}, this reader knows 1")
    at = 20
    strings = []
    for _ in range(nstrings):
        (n,) = struct.unpack_from("<H", data, at)
        at += 2
        strings.append(data[at:at + n].decode("utf-8"))
        at += n

    def name_of(i):
        return "" if i == 0xFFFF else strings[i]

    kinds = []
    for _ in range(types):
        (n,) = struct.unpack_from("<H", data, at)
        at += 2
        name = data[at:at + n].decode("utf-8")
        at += n
        sc, cl, sub, rg, tr, side, neurons, tin, tout = struct.unpack_from("<HHHHBBHII", data, at)
        at += struct.calcsize("<HHHHBBHII")
        kinds.append(Kind(name, name_of(sc), name_of(cl), name_of(sub), name_of(rg), tr, side, neurons, tin, tout))
    e = np.frombuffer(data, dtype=np.dtype([("a", "<u2"), ("b", "<u2"), ("w", "<u4")]), count=edges, offset=at)
    return kinds, e["a"].astype(np.int64), e["b"].astype(np.int64), e["w"].astype(np.float64)


class Plan:
    """The wiring plan (rvmind plan) with the connectome's names beside it."""

    def __init__(self, plan_path, connectome_path=None):
        data = open(plan_path, "rb").read()
        if data[:4] != b"RVMP":
            raise ValueError(f"{plan_path} is not a plan file (RVMP)")
        version, kinds, edges = struct.unpack_from("<III", data, 4)
        at = 16
        table = np.frombuffer(data, dtype=np.uint8, count=4 * kinds, offset=at).reshape(kinds, 4)
        at += 4 * kinds
        self.part, self.role, self.target, self.effect = (table[:, i].astype(np.int64) for i in range(4))
        e = np.frombuffer(data, dtype=np.dtype([("a", "<u2"), ("b", "<u2"), ("w", "<u4")]), count=edges, offset=at)
        at += 8 * edges
        self.src, self.dst, self.synapses = e["a"].astype(np.int64), e["b"].astype(np.int64), e["w"].astype(np.float64)
        segments, actions = struct.unpack_from("<II", data, at)
        at += 8
        self.action_mask = np.frombuffer(data, dtype=np.uint8, count=segments * actions, offset=at).reshape(segments, actions).astype(bool)
        self.kinds = kinds
        self.local = np.zeros(kinds, np.int64)
        self.of_part = []
        for p in range(3):
            members = np.nonzero(self.part == p)[0]
            self.local[members] = np.arange(len(members))
            self.of_part.append(members)
        self.size = [len(m) for m in self.of_part]
        self.total_in = np.zeros(kinds)
        np.add.at(self.total_in, self.dst, self.synapses)
        self.names = None
        if connectome_path is not None:
            named, a, b, w = read_connectome(connectome_path)
            if len(named) != kinds:
                raise ValueError(f"the connectome has {len(named)} kinds and the plan {kinds}: they are not of one making")
            if len(a) != edges or not (np.array_equal(np.sort(a * 65536 + b), np.sort(self.src * 65536 + self.dst))):
                raise ValueError("the connectome's connections are not the plan's")
            self.names = named

    def kinds_of(self, part, roles):
        members = self.of_part[part]
        return np.nonzero(np.isin(self.role[members], roles))[0]

    def edges(self, source, target, tunes=None):
        keep = (self.part[self.src] == source) & (self.part[self.dst] == target)
        if tunes is not None:
            keep &= (self.effect[self.src] == TUNES) == tunes
        return self.src[keep], self.dst[keep], self.synapses[keep]

    # --- the mushroom body, by the connectome's names ---

    def brain_kinds_where(self, test):
        """Places within the brain part of the kinds whose Kind passes `test`."""
        if self.names is None:
            raise ValueError("the plan was read without its connectome: the kinds have no names")
        members = self.of_part[BRAIN]
        return np.array([i for i, g in enumerate(members) if test(self.names[g])], dtype=np.int64)

    def mushroom_body(self):
        """The mushroom body's kinds (places within the brain part): Kenyon cells, the APL cell,
        the output cells (MBON), the dopamine cells (DAN: PAM, PPL1, PPL2), and the kinds that
        bring the Kenyon cells what they hear of (every brain kind with connections onto them,
        weighted by the synapses it makes on them)."""
        kc = self.brain_kinds_where(lambda k: k.cls == "Kenyon_Cell" or k.name.startswith("KC"))
        apl = self.brain_kinds_where(lambda k: k.name.startswith("APL"))
        mbon = self.brain_kinds_where(lambda k: k.cls == "MBON" or k.name.startswith("MBON"))
        dan = self.brain_kinds_where(lambda k: k.name.startswith(("PAM", "PPL1", "PPL2")))
        members = self.of_part[BRAIN]
        is_kc = np.zeros(self.kinds, bool)
        is_kc[members[kc]] = True
        into = is_kc[self.dst] & (self.part[self.src] == BRAIN) & ~is_kc[self.src]
        weight = np.zeros(self.size[BRAIN])
        np.add.at(weight, self.local[self.src[into]], self.synapses[into])
        inputs = np.nonzero(weight > 0)[0]
        # What the output cells speak to (where what the Kenyon cells learnt goes on to).
        is_mbon = np.zeros(self.kinds, bool)
        is_mbon[members[mbon]] = True
        out_of = is_mbon[self.src] & (self.part[self.dst] == BRAIN)
        reach = np.zeros(self.size[BRAIN])
        np.add.at(reach, self.local[self.dst[out_of]], self.synapses[out_of])
        return {"kc": kc, "apl": apl, "mbon": mbon, "dan": dan, "inputs": inputs, "input_weight": weight[inputs],
                "mbon_targets": np.nonzero(reach > 0)[0], "mbon_target_weight": reach[reach > 0]}
