"""TIFU-KNN adapted to next-item ranking with user-level splits -- a no-training,
transaction-aware reference (X3b).

Hu, He, Gao, Zhang, "Modeling Personalized Item Frequency Information for Next-basket
Recommendation", SIGIR 2020, section 3.2. An adaptation, not a reproduction:

  basket vector   a transaction as a 0/1 vector over the catalog (the paper's).
  groups          the n baskets of a user, oldest first, are cut into m consecutive
                  groups (m = the NUMBER of groups, as in the paper). The paper's rule for
                  an uneven cut can leave the first group empty, and it does not say what
                  happens for n < m; here the sizes are as equal as possible with the
                  extra baskets in the NEWER groups (the released code's rule), and for
                  n <= m every basket is its own group.
  within a group  basket j of a group of size x (oldest first) has weight r_b^(x - j);
                  the group vector is the average of the weighted baskets (the paper's
                  formula, with x the size of that group). The released code decays from
                  the newest basket of the whole history instead.
  across groups   group i of g (oldest first) has weight r_g^(g - i); the user vector is
                  the average of the weighted group vectors. The newest group always has
                  weight 1 (the released code uses m in the exponent even when g < m).
  neighbours      the k training users nearest in Euclidean distance; equal distances are
                  broken by training-user order (distances rounded to 1e-9 first, so the
                  order does not depend on floating-point noise). A training user's
                  vector includes the held-out target as the last basket: all of a
                  training user's data is training data.
  prediction      P = alpha * u + (1 - alpha) * mean of the neighbours' vectors.

P is one score per catalog item and goes through the same harness as every model
(mid-rank ties, fixed denominator, masked and unmasked full-catalog ranking). The method
is deterministic: there are no seeds.

    uv run python -m mvcp.baselines.tifuknn tune --out results/rev1_katchers
    uv run python -m mvcp.baselines.tifuknn eval --split test --k 300 --m 2 --rb 0.9 \\
        --rg 0.7 --alpha 0.5 --out results/rev1_katchers     # after the pre-registration
"""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from ..data import negatives as neg
from ..data.dataset import SequenceCollator, UserSeq
from ..eval.harness import evaluate

GRID = {"k": (100, 300, 500, 700, 900, 1100, 1300), "m": (1, 2, 3, 5, 7),
        "rb": (0.1, 0.3, 0.5, 0.7, 0.9, 1.0), "rg": (0.1, 0.3, 0.5, 0.7, 0.9, 1.0),
        "alpha": tuple(round(0.1 * i, 1) for i in range(11))}
STRATA = {"overall": lambda s: True, "novel": lambda s: not s.repeat,
          "repeat": lambda s: s.repeat, "copurchase": lambda s: s.has_copurchase}


def baskets(s: UserSeq, with_target: bool = False) -> list[list[int]]:
    """The user's transactions, oldest first (plus the target as the last one)."""
    out: dict[int, list[int]] = {}
    for it, tx in zip(s.items, s.txn_ids):
        out.setdefault(tx, []).append(it)
    return [out[t] for t in sorted(out)] + ([[s.target]] if with_target else [])


def group_sizes(n: int, m: int) -> list[int]:
    """Sizes of the consecutive groups, oldest first."""
    if n <= m:
        return [1] * n
    return [n // m] * (m - n % m) + [n // m + 1] * (n % m)


def basket_weights(n: int, m: int, rb: float, rg: float) -> np.ndarray:
    """(n,) the weight of each basket in the user vector, oldest first."""
    sizes = group_sizes(n, m)
    g = len(sizes)
    w = [rg ** (g - i) / g * rb ** (x - j) / x
         for i, x in enumerate(sizes, 1) for j in range(1, x + 1)]
    return np.array(w, dtype=np.float64)


def vectors(seqs: dict[int, UserSeq], num_items: int, m: int, rb: float, rg: float,
            with_target: bool) -> sp.csr_matrix:
    """(users, num_items) user vectors, rows in the order of ``seqs``."""
    rows, cols, vals = [], [], []
    for r, s in enumerate(seqs.values()):
        bs = baskets(s, with_target)
        for b, w in zip(bs, basket_weights(len(bs), m, rb, rg)):
            items = sorted(set(b))
            rows += [r] * len(items)
            cols += items
            vals += [w] * len(items)
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(seqs), num_items),
                         dtype=np.float64)        # duplicate (row, item) entries are summed


def neighbour_order(ve: sp.csr_matrix, vt: sp.csr_matrix, kmax: int) -> np.ndarray:
    """(eval users, kmax) training-user rows by increasing Euclidean distance."""
    d2 = (np.asarray(ve.multiply(ve).sum(1)) + np.asarray(vt.multiply(vt).sum(1)).T
          - 2.0 * (ve @ vt.T).toarray())
    order = np.argsort(np.round(d2, 9), axis=1, kind="stable")
    return order[:, :min(kmax, vt.shape[0])]


def neighbour_sums(order: np.ndarray, vt: sp.csr_matrix, ks) -> dict[int, np.ndarray]:
    """{k: (eval users, num_items) sum of the k nearest training vectors}, k capped at
    the number of training users; built incrementally over increasing k."""
    e, out, acc, lo = order.shape[0], {}, None, 0
    for k in sorted(ks):
        hi = min(k, order.shape[1])
        if hi > lo:
            idx = order[:, lo:hi]
            pick = sp.csr_matrix((np.ones(idx.size), (np.repeat(np.arange(e), hi - lo),
                                                      idx.ravel())),
                                 shape=(e, vt.shape[0]))
            add = (pick @ vt).toarray()
            acc = add if acc is None else acc + add
            lo = hi
        out[k] = acc.copy()
    return out


def predict(ve: sp.csr_matrix, nsum: np.ndarray, k: int, n_train: int,
            alpha: float) -> np.ndarray:
    return alpha * ve.toarray() + (1.0 - alpha) * nsum / min(k, n_train)


def fast_ndcg(p: np.ndarray, seqs: dict[int, UserSeq], at: int = 10) -> dict[str, np.ndarray]:
    """Per-user NDCG@at under the harness's two full-catalog protocols (mid-rank ties);
    equal to ``evaluate`` (tested) and vectorized for the grid."""
    users = list(seqs.values())
    rows = np.arange(len(users))
    tgt = np.array([s.target for s in users])
    s_t = p[rows, tgt][:, None]
    hist = np.zeros(p.shape, dtype=bool)
    for r, s in enumerate(users):
        seen = s.items if s.history_items is None else s.history_items
        hist[r, list(set(seen))] = True
    hist[rows, tgt] = False
    gt, eq = p > s_t, p == s_t
    out = {}
    for name, keep in (("full_nomask", np.ones_like(hist)), ("full", ~hist)):
        rank = (gt & keep).sum(1) + 0.5 * ((eq & keep).sum(1) - 1)
        out[name] = np.where(rank < at, 1.0 / np.log2(rank + 2.0), 0.0)
    return out


def tune(train: dict[int, UserSeq], val: dict[int, UserSeq], num_items: int,
         grid: dict = GRID) -> list[dict]:
    """Every grid point's validation NDCG@10 (masked and unmasked, by stratum)."""
    flags = {name: np.array([f(s) for s in val.values()]) for name, f in STRATA.items()}
    rows = []
    for m in grid["m"]:
        for rb, rg in itertools.product(grid["rb"], grid["rg"]):
            if m == 1 and rg != grid["rg"][-1]:
                continue                      # one group: r_g does not enter
            vt = vectors(train, num_items, m, rb, rg, with_target=True)
            ve = vectors(val, num_items, m, rb, rg, with_target=False)
            sums = neighbour_sums(neighbour_order(ve, vt, max(grid["k"])), vt, grid["k"])
            for k, alpha in itertools.product(grid["k"], grid["alpha"]):
                nd = fast_ndcg(predict(ve, sums[k], k, vt.shape[0], alpha), val)
                rows.append({"k": k, "m": m, "rb": rb, "rg": rg, "alpha": alpha,
                             **{f"{proto}_{name}": float(nd[proto][keep].mean())
                                for proto in nd for name, keep in flags.items()}})
    return rows


def best(rows: list[dict], key: str = "full_overall") -> dict:
    """The grid point with the highest validation score; ties go to the first in the
    order k, m, r_b, r_g, alpha ascending."""
    return max(sorted(rows, key=lambda r: (r["k"], r["m"], r["rb"], r["rg"], r["alpha"])),
               key=lambda r: r[key])


def scorer(p: np.ndarray, seqs: dict[int, UserSeq]):
    """``evaluate``'s scorer: the rows of ``p`` in the order of ``seqs`` (checked against
    each batch's targets)."""
    tgt = torch.tensor([s.target for s in seqs.values()])
    cursor = [0]

    def score(batch):
        b = batch["target"].shape[0]
        lo, cursor[0] = cursor[0], cursor[0] + b
        assert torch.equal(batch["target"].cpu(), tgt[lo:lo + b]), "user order changed"
        return torch.from_numpy(p[lo:lo + b])
    return score


def run(train: dict[int, UserSeq], users: dict[int, UserSeq], num_items: int, k: int,
        m: int, rb: float, rg: float, alpha: float, negatives, cold_users=frozenset(),
        max_seq_len: int = 64, max_num_txn: int = 52) -> dict:
    """Score ``users`` with one configuration and evaluate through the harness."""
    vt = vectors(train, num_items, m, rb, rg, with_target=True)
    ve = vectors(users, num_items, m, rb, rg, with_target=False)
    sums = neighbour_sums(neighbour_order(ve, vt, k), vt, [k])
    p = predict(ve, sums[k], k, vt.shape[0], alpha)
    return evaluate(scorer(p, users), users, SequenceCollator(max_seq_len, max_num_txn),
                    negatives, num_items, cold_users=set(cold_users))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune", help="the whole grid on the validation users")
    e = sub.add_parser("eval", help="one configuration, through the harness")
    for p in (t, e):
        p.add_argument("--data-dir", default="data")
        p.add_argument("--out", default="results/rev1_katchers")
    e.add_argument("--split", choices=("val", "test"), required=True)
    for name, typ in (("k", int), ("m", int), ("rb", float), ("rg", float), ("alpha", float)):
        e.add_argument(f"--{name}", type=typ, required=True)
    a = ap.parse_args()

    from ..pipeline import load_bundle
    b = load_bundle(a.data_dir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "tune":
        rows = tune(b.seqs["train"], b.seqs["val"], b.num_items)
        top = best(rows)
        (out / "tifuknn_grid_val.json").write_text(json.dumps(
            {"grid": {k: list(v) for k, v in GRID.items()}, "selected_by": "full_overall",
             "best": top, "rows": rows}, indent=1))
        print(json.dumps(top, indent=2))
        return
    users = b.seqs[a.split]
    res = run(b.seqs["train"], users, b.num_items, a.k, a.m, a.rb, a.rg, a.alpha,
              neg.build(users, b.num_items, 0, mode="corrected"), b.cold_users)
    name = "tifuknn" + ("_val" if a.split == "val" else "")
    (out / "per_user").mkdir(exist_ok=True)
    with gzip.open(out / "per_user" / f"{name}_seed0.json.gz", "wt") as f:
        json.dump([{"user_idx": r.user_idx, "repeat": r.repeat,
                    "has_copurchase": r.has_copurchase, "n_txn": r.n_txn, "cold": r.cold,
                    "full": r.full, "sampled": r.sampled, "full_nomask": r.full_nomask}
                   for r in res["per_user"]], f)
    (out / f"{name}_seed0.json").write_text(json.dumps(
        {"model": name, "seed": 0, "eval_split": a.split,
         "config": {"k": a.k, "m": a.m, "rb": a.rb, "rg": a.rg, "alpha": a.alpha},
         "full_catalog": res["full_catalog"], "sampled_1to49": res["sampled_1to49"],
         "full_nomask": res["full_nomask"]}, indent=2))
    print("full-catalog overall:", res["full_catalog"]["overall"])
    print("unmasked overall:", res["full_nomask"]["overall"])


if __name__ == "__main__":
    main()
