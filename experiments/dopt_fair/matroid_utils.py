"""Partition-matroid helpers: strata labels, quotas, random feasible designs."""
import numpy as np

import grouped_synth as gs


def labels_from_partition(p, groups):
    """groups = list of index-arrays (a partition of 0..p-1) -> per-candidate stratum label."""
    lab = np.full(p, -1, dtype=int)
    for g, idx in enumerate(groups):
        lab[np.asarray(idx, dtype=int)] = g
    if (lab < 0).any():
        raise ValueError("partition does not cover all candidates")
    return lab


def build_caps(lab, G, k, regime):
    sizes = [int((lab == g).sum()) for g in range(G)]
    base = gs.caps_skewed(G, k) if regime == "skewed" else gs.caps_balanced(G, k)
    return gs.clip_caps(base, sizes, k)


def random_matroid(lab, caps, rng):
    """Feasible random selection: draw candidates respecting per-stratum caps until full."""
    rem = list(caps)
    order = rng.permutation(len(lab))
    S = []
    for j in order:
        g = lab[j]
        if rem[g] > 0:
            S.append(int(j)); rem[g] -= 1
        if sum(rem) == 0:
            break
    return sorted(S)
