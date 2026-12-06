"""Re-drawn user splits of one bundle: new test users for a fixed model and its fixed
hyperparameters (X5).

The split that every earlier run used keeps its role: its test users are fold 0 and are
never a test fold here. The other users -- the original train and validation users -- are
shuffled once with a fixed seed and cut into folds 1..4. With fold j as the test users,
the next fold (j mod 4) + 1 is the validation set and everything else, fold 0 included,
is the training set, so the three sizes stay those of the original split.

Only the membership changes. A user's history, target and strata flags are the bundle's.
"""
from __future__ import annotations

import numpy as np

from .dataset import UserSeq

FOLD_SEED = 20261128
N_FOLDS = 4


def fold_users(seqs: dict[str, dict[int, UserSeq]]) -> dict[int, list[int]]:
    """{0: the original test users, 1..4: a seeded partition of the others}, each sorted."""
    pool = np.array(sorted(set(seqs["train"]) | set(seqs["val"])))
    perm = np.random.default_rng(FOLD_SEED).permutation(len(pool))
    chunks = np.array_split(pool[perm], N_FOLDS)
    return {0: sorted(seqs["test"]),
            **{j + 1: sorted(int(u) for u in c) for j, c in enumerate(chunks)}}


def refold(seqs: dict[str, dict[int, UserSeq]], fold: int) -> dict[str, dict[int, UserSeq]]:
    """The splits with fold ``fold`` (1..4) as the test users; users in user_idx order."""
    if fold not in range(1, N_FOLDS + 1):
        raise ValueError(f"fold must be 1..{N_FOLDS}, got {fold}")
    folds = fold_users(seqs)
    every = {u: s for split in ("train", "val", "test") for u, s in seqs[split].items()}
    val = fold % N_FOLDS + 1
    members = {"test": folds[fold], "val": folds[val],
               "train": sorted(u for k, us in folds.items() if k not in (fold, val)
                               for u in us)}
    return {split: {u: every[u] for u in members[split]}
            for split in ("train", "val", "test")}
