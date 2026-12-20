"""Ragnavoxel Humanity brain atlas & FlyEM-to-Human regional expansion (ported 1:1 from
ragnavoxel/src/humanity/Connectome.cpp and ragnavoxel/src/humanity/Nerves.cpp).

Maps every one of the 11,751 FlyEM male CNS cell types onto its exact human `BrainRole`
and 3D anatomical lobe inside a 1.45 kg human brain (MNI-proportioned coordinates in meters:
X left[-]/right[+], Y posterior[-]/anterior[+], Z inferior[-]/superior[+]), computing:
  - Exact human regional mass shares, neuron counts (Azevedo 86B), and synapses/neuron
  - Regional expansion ratios (`copies = human_neurons / fly_neurons`)
  - 3D anatomical ellipsoid centers & semi-axes per region (respecting left/right lateralization)
  - Human-proportioned cortical column budgets for `BrainHop` regional expansion
"""
from dataclasses import dataclass

import numpy as np

from .plan import BODY, BRAIN, EYE

BRAIN_ROLES = (
    "Planning",      # 0: frontal cortex (33.5% mass, 5.9B neurons)
    "Movement",      # 1: motor cortex + basal ganglia (6.5% mass, 0.7B neurons)
    "BodySense",     # 2: parietal cortex (15.5% mass, 3.1B neurons)
    "Hearing",       # 3: temporal cortex & language comprehension (18.0% mass, 2.8B neurons)
    "Sight",         # 4: occipital cortex (8.0% mass, 2.9B neurons)
    "Smell",         # 5: olfactory bulb (0.01% mass, 0.006B neurons)
    "Memory",        # 6: hippocampus (0.6% mass, 0.08B neurons, 15,000 syn/cell)
    "Feeling",       # 7: insula, cingulate & amygdala (3.05% mass, 0.624B neurons)
    "Relay",         # 8: thalamus (1.2% mass, 0.1B neurons)
    "Regulation",    # 9: hypothalamus (0.3% mass, 0.02B neurons)
    "Coordination",  # 10: cerebellum (10.3% mass, 69.03B neurons)
    "Vital",         # 11: midbrain, pons & medulla (2.6% mass, 0.26B neurons)
)
ROLE_INDEX = {r: i for i, r in enumerate(BRAIN_ROLES)}


@dataclass(frozen=True)
class HumanRegionSpec:
    role: str
    mass_share: float        # share of 1.45 kg human brain mass (Nerves.cpp)
    neurons: float           # human neuron count in this role (Azevedo, Nerves.cpp)
    synapses_per_cell: float # mean synapses per neuron in this role (Nerves.cpp)
    # Anatomical 3D center (right-hemisphere positive X; mirrored for left-only types) and
    # semi-axes (rx, ry, rz) in meters in a 1.45 kg human cranium (~16.5 x 13.5 x 10.5 cm).
    center_r: tuple          # (x_right, y_ap, z_si) in meters
    radii: tuple             # (rx, ry, rz) in meters
    bilateral_sep: bool = True   # True if distinct left/right lobes


# Exact Nerves.cpp (lines 26-43) aggregated by BrainRole + MNI-proportioned 3D human anatomy.
HUMAN_REGIONS = {
    "Planning":     HumanRegionSpec("Planning",     0.3350, 5.900e9,  7000.0, (0.032,  0.048,  0.026), (0.028, 0.034, 0.036), True),
    "Movement":     HumanRegionSpec("Movement",     0.0650, 0.700e9,  9286.0, (0.028,  0.002,  0.034), (0.022, 0.016, 0.028), True),
    "BodySense":    HumanRegionSpec("BodySense",    0.1550, 3.100e9,  7000.0, (0.034, -0.036,  0.044), (0.028, 0.026, 0.026), True),
    "Hearing":      HumanRegionSpec("Hearing",      0.1800, 2.800e9,  7000.0, (0.052, -0.014, -0.010), (0.016, 0.038, 0.022), True),
    "Sight":        HumanRegionSpec("Sight",        0.0800, 2.900e9,  5000.0, (0.024, -0.076,  0.006), (0.022, 0.020, 0.024), True),
    "Smell":        HumanRegionSpec("Smell",        0.0001, 0.006e9,  3000.0, (0.006,  0.050, -0.030), (0.003, 0.010, 0.004), True),
    "Memory":       HumanRegionSpec("Memory",       0.0060, 0.080e9, 15000.0, (0.027, -0.022, -0.016), (0.007, 0.018, 0.009), True),
    "Feeling":      HumanRegionSpec("Feeling",      0.0305, 0.624e9,  7038.0, (0.024,  0.004,  0.006), (0.016, 0.032, 0.020), True),
    "Relay":        HumanRegionSpec("Relay",        0.0120, 0.100e9,  5000.0, (0.012, -0.015,  0.006), (0.009, 0.014, 0.010), True),
    "Regulation":   HumanRegionSpec("Regulation",   0.0030, 0.020e9,  4000.0, (0.004,  0.000, -0.014), (0.005, 0.008, 0.006), False),
    "Coordination": HumanRegionSpec("Coordination", 0.1030, 69.03e9,    30.0, (0.028, -0.065, -0.038), (0.026, 0.022, 0.020), True),
    "Vital":        HumanRegionSpec("Vital",        0.0260, 0.260e9,  4000.0, (0.006, -0.028, -0.044), (0.012, 0.014, 0.028), False),
}

# Anatomical positions for peripheral Eye (retinas) and Body (spinal cord) parts in meters
EYE_SPEC = HumanRegionSpec("Sight", 0.002, 0.2e9, 1000.0, (0.032, 0.085, -0.012), (0.012, 0.012, 0.012), True)
CORD_SPEC = HumanRegionSpec("BodySense", 0.035, 0.2e9, 5000.0, (0.000, -0.035, -0.280), (0.008, 0.008, 0.200), False)


def _starts(s, prefixes):
    return any(s.startswith(p) for p in prefixes)


def region_of_name(n: str) -> str:
    """Exact port of Connectome.cpp's regionOfName()."""
    if n.startswith("KC"):
        return "Memory"
    if n.startswith("MBON"):
        return "Planning"
    if _starts(n, ("PAM", "PPL", "PPM", "DAN")):
        return "Feeling"
    if _starts(n, ("FB", "EB", "PB", "NO", "ER", "EPG", "PEG", "PEN", "PFN", "PFL", "PFR", "PFG",
                   "FC", "FS", "FR", "hDelta", "vDelta", "Delta7", "LAL", "CRE", "LNO", "LCNO",
                   "GLNO", "SA", "IbSps", "ExR")):
        return "Movement"
    if _starts(n, ("ORN", "lLN", "vLN", "v2LN", "il3LN", "l2LN", "AL-", "ALIN", "ALON", "ALBN",
                   "DA1", "DA2", "DA3", "DA4", "DC1", "DC2", "DC3", "DC4",
                   "DL1", "DL2", "DL3", "DL4", "DL5", "DM1", "DM2", "DM3", "DM4", "DM5", "DM6",
                   "DP1", "VA1", "VA2", "VA3", "VA4", "VA5", "VA6", "VA7",
                   "VC1", "VC2", "VC3", "VC4", "VC5", "VL1", "VL2",
                   "VM1", "VM2", "VM3", "VM4", "VM5", "VM6", "VM7",
                   "VP1", "VP2", "VP3", "VP4", "VP5", "D_ad", "V_", "M_", "Z_", "mAL")):
        return "Smell"
    if n.startswith("LH"):
        return "Feeling"
    if _starts(n, ("AMMC", "WED", "AVLP", "PVLP", "JO", "SAD", "vpoEN", "vpoIN", "pMP", "aSP", "pIP", "pC1", "pC2", "CB1")):
        return "Hearing"
    if _starts(n, ("PLP", "AOTU", "LT", "LC", "LPLC", "LPC", "LLPC", "MeVP", "MeVC", "LoVP", "LoVC",
                   "aMe", "OA-AL2", "TuBu", "TuTu", "OCG", "OLVC", "LPT", "MeVPMe", "MeTu", "CL0", "CL1")):
        return "Sight"
    if _starts(n, ("IPC", "DH", "ITP", "CA-LP", "PI", "NSC", "CRZ", "SIFa", "AstA", "DMS", "Hugin", "PRW", "FLA", "ISN", "ANXXX")):
        return "Regulation"
    if _starts(n, ("GNG", "PS", "IPS", "SPS", "CAN", "VES", "DNg", "MN", "CvN", "AN_GNG", "SEZ", "OA-V")):
        return "Vital"
    if _starts(n, ("SMP", "SIP", "DNp", "pMP2", "DSKMP", "SLP", "DN1", "DN2", "DN3", "LNd", "LPN", "s-LNv", "l-LNv", "5th")):
        return "Feeling"
    return "Planning"


def classify_human_role(kind) -> tuple[str, bool]:
    """Exact port of Connectome.cpp's classify() -> (BrainRole name, in_brain)."""
    sc, cl, sub, name = kind.superclass, kind.cls, kind.subclass, kind.name
    if sc == "ol_sensory":
        return "Sight", False
    if sc == "ol_intrinsic":
        return "Sight", True
    if sc in ("visual_projection", "visual_projection_tbc"):
        return "Relay", True
    if sc == "visual_centrifugal":
        return "Sight", True
    if sc in ("cb_sensory", "sensory_descending"):
        if cl == "olfactory":
            return "Smell", False
        if cl in ("mechanosensory", "mechanosensory_tbc") and (sub in ("auditory", "wind_gravity") or name.startswith("JO")):
            return "Hearing", False
        if cl == "gustatory":
            return "Feeling", False
        return "BodySense", False
    if sc == "cb_motor":
        return "Vital", True
    if sc in ("cb_endocrine", "cb_efferent"):
        return "Regulation", True
    if sc in ("descending_neuron", "efferent_descending"):
        return "Movement", True
    if sc in ("ascending_neuron", "efferent_ascending"):
        return "BodySense", True
    if sc in ("sensory_ascending", "sensory_ascending_tbc", "vnc_sensory"):
        return "BodySense", False
    if sc == "vnc_motor":
        return "Movement", False
    if sc in ("vnc_endocrine", "vnc_efferent"):
        return "Regulation", False
    if sc == "vnc_intrinsic":
        return "Coordination", True
    # Brain intrinsic types
    if cl == "Kenyon_Cell":
        return "Memory", True
    if cl == "MBON":
        return "Planning", True
    if cl == "DAN":
        return "Feeling", True
    if cl == "CX":
        return "Movement", True
    if cl in ("ALLN", "ALIN", "ALPN", "ALON"):
        return "Smell", True
    if cl == "SEZPN":
        return "Vital", True
    return region_of_name(name), True


def build_human_wiring(plan):
    """Port of Connectome.cpp's buildBrainWiring(): assigns every kind in `plan` its human
    BrainRole, regional expansion factor (`copies`), human neuron count, and human synapse
    density multiplier."""
    if plan.names is None:
        raise ValueError("Plan must be loaded with its connectome file to build human wiring")
    roles = np.zeros(plan.kinds, dtype=np.int64)
    in_brain = np.zeros(plan.kinds, dtype=bool)
    fly_neurons = np.array([max(1, k.neurons) for k in plan.names], dtype=np.float64)
    for i, k in enumerate(plan.names):
        r, ib = classify_human_role(k)
        roles[i] = ROLE_INDEX[r]
        in_brain[i] = ib

    # Fly neurons per BrainRole (in brain) -> exact copies factor to match Nerves.cpp human counts
    fly_by_role = np.zeros(len(BRAIN_ROLES), dtype=np.float64)
    for i in range(plan.kinds):
        if in_brain[i]:
            fly_by_role[roles[i]] += fly_neurons[i]

    role_copies = np.ones(len(BRAIN_ROLES), dtype=np.float64)
    role_syn_scale = np.ones(len(BRAIN_ROLES), dtype=np.float64)
    mean_human_syn = 7000.0
    for r_idx, r_name in enumerate(BRAIN_ROLES):
        spec = HUMAN_REGIONS[r_name]
        if fly_by_role[r_idx] > 0:
            role_copies[r_idx] = spec.neurons / fly_by_role[r_idx]
        role_syn_scale[r_idx] = spec.synapses_per_cell / mean_human_syn

    # Per-kind human neuron count (scaled cleanly) and regional mass share
    human_neurons = np.zeros(plan.kinds, dtype=np.float64)
    mass_share = np.zeros(plan.kinds, dtype=np.float64)
    syn_prior = np.ones(plan.kinds, dtype=np.float64)
    for i in range(plan.kinds):
        r_idx = roles[i]
        spec = HUMAN_REGIONS[BRAIN_ROLES[r_idx]]
        human_neurons[i] = fly_neurons[i] * role_copies[r_idx]
        mass_share[i] = spec.mass_share
        # Gently damped human synapse density prior (sqrt keeps dynamics well-conditioned)
        syn_prior[i] = float(np.sqrt(max(0.25, role_syn_scale[r_idx])))

    return {
        "roles": roles,
        "in_brain": in_brain,
        "role_copies": role_copies,
        "human_neurons": human_neurons,
        "mass_share": mass_share,
        "syn_prior": syn_prior,
    }


def cortical_region_groups(plan, total_rank=384):
    """Partition the 7,410 brain kinds into their human cortical/subcortical regions and
    allocate cortical microcircuit capacity (`rank_r`) proportionally to Nerves.cpp human
    brain mass shares!

    Returns list of (role_name, local_kind_indices [np.ndarray], allocated_rank [int])."""
    hw = build_human_wiring(plan)
    brain_global = plan.of_part[BRAIN]
    brain_roles = hw["roles"][brain_global]

    # Collect present roles in the brain part with their human mass share
    present = []
    for r_idx, r_name in enumerate(BRAIN_ROLES):
        local_idx = np.nonzero(brain_roles == r_idx)[0]
        if len(local_idx) == 0:
            continue
        present.append((r_name, local_idx, HUMAN_REGIONS[r_name].mass_share))

    # Allocate rank strictly proportional to human brain mass (with a small floor of 16 so
    # tiny critical subcortical regions like hypothalamus/hippocampus/olfactory stay active).
    floor = 16
    remaining = max(0, total_rank - floor * len(present))
    total_mass = sum(m for _, _, m in present)
    raw = [floor + remaining * (m / total_mass) for _, _, m in present]
    # Round to multiples of 8 for Tensor Core efficiency while preserving total_rank closely
    ranks = [max(8, int(round(x / 8.0)) * 8) for x in raw]
    return [(name, idx, rk) for (name, idx, _), rk in zip(present, ranks)]
