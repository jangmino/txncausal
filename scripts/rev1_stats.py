"""Revision-1 statistics (section 1, V7): the three gates
of a paired comparison B - A as intervals AND p-values, the Holm correction, and a fast
loader of the per-user records. A library for the scripts/rev1_*.py reports.

Gates of mean(B - A), paired by seed and user (the rule of mvcp.compare, vectorized, with
n_boot 10,000):
  user bootstrap   the per-user differences are averaged over seeds, users are resampled;
                   CI95 = percentiles 2.5 / 97.5, p = two-sided percentile-bootstrap p
  Wilcoxon         signed-rank test on the same seed-averaged per-user differences
  two-level        seeds and users are both resampled (seed x user); CI95 and p as above
Bootstrap p (two-sided): 2 * min(#{boot <= 0} + 1, #{boot >= 0} + 1) / (n_boot + 1), capped
at 1 -- the smallest value is 2 / 10,001.
Holm: within a family, each gate's p-values are corrected separately (step-down).
Grades (plan section 1): all three corrected p < 0.05 = confirmed (the sign says for
whom), some = trend, none = not significant. The Wilcoxon gate counts only when its rank
sums point the same way as the mean difference (``w_agree``).
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, wilcoxon

N_BOOT = 10_000
PROTOS = ("full", "full_nomask", "sampled")
LABEL = {"full": "masked", "full_nomask": "unmasked", "sampled": "1:49"}
KEY = {"full": "full_catalog", "full_nomask": "full_nomask", "sampled": "sampled_1to49"}
STRATA = {
    "overall": lambda r: np.ones(len(r["users"]), bool),
    "novel": lambda r: ~r["repeat"],
    "repeat": lambda r: r["repeat"],
    "copurchase": lambda r: r["cop"],
    "single_only": lambda r: ~r["cop"],
    "cop_novel": lambda r: r["cop"] & ~r["repeat"],
    "cop_repeat": lambda r: r["cop"] & r["repeat"],
    "single_novel": lambda r: ~r["cop"] & ~r["repeat"],
    "single_repeat": lambda r: ~r["cop"] & r["repeat"],
}


def parse_seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1))
        elif part.strip():
            out.append(int(part))
    return out


def load(d, name: str, seeds, split: str = "test") -> dict:
    """Per-user records of one result name: users sorted by user_idx, flags, and
    x[protocol][metric] = (seeds, users) array. Missing seeds are left out."""
    suf = "_val" if split == "val" else ""
    out = {"name": name, "seeds": [], "x": {}}
    stack: dict = {}
    for s in seeds:
        f = Path(d, "per_user", f"{name}{suf}_seed{s}.json.gz")
        if not f.exists():
            continue
        with gzip.open(f, "rt") as fh:
            recs = sorted(json.load(fh), key=lambda r: r["user_idx"])
        users = np.array([r["user_idx"] for r in recs])
        if "users" not in out:
            out["users"] = users
            out["repeat"] = np.array([r["repeat"] for r in recs], bool)
            out["cop"] = np.array([r["has_copurchase"] for r in recs], bool)
            out["n_txn"] = np.array([r["n_txn"] for r in recs])
            out["metrics"] = sorted(next(recs[0][p] for p in PROTOS if recs[0].get(p)))
            out["extra"] = [frozenset(r.get("extra_strata") or ()) for r in recs]
            stack = {p: [] for p in PROTOS if recs[0].get(p)}   # old records: no full_nomask
        assert np.array_equal(users, out["users"]), f"user order differs: {f}"
        for p in stack:
            stack[p].append([[r[p][m] for m in out["metrics"]] for r in recs])
        out["seeds"].append(s)
    if not out["seeds"]:
        raise SystemExit(f"no per-user records for {name}{suf} in {d}")
    for p in stack:
        arr = np.array(stack[p], dtype=np.float64)            # (S, U, K)
        out["x"][p] = {m: arr[:, :, k] for k, m in enumerate(out["metrics"])}
    return out


def boot_p(boots: np.ndarray) -> float:
    n = len(boots)
    return float(min(1.0, 2.0 * min(np.sum(boots <= 0) + 1, np.sum(boots >= 0) + 1) / (n + 1)))


def gates(A: np.ndarray, B: np.ndarray, groups: list[np.ndarray] | None = None,
          n_boot: int = N_BOOT, seed: int = 0, chunk: int = 250) -> dict:
    """The three gates of mean(B - A) for (seeds, users) matrices paired by seed and user.
    A one-row A or B (a deterministic method) is paired with every seed of the other.
    ``groups``: index arrays partitioning the users (folds); the two-level bootstrap then
    resamples users inside each group and the seed indices jointly across groups."""
    A, B = np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(B, float))
    D = B - A                                              # (S, U), broadcast
    S, U = D.shape
    d = D.mean(0)
    rng = np.random.default_rng(seed)
    ub = np.concatenate([d[rng.integers(0, U, (min(chunk, n_boot - i), U))].mean(1)
                         for i in range(0, n_boot, chunk)])
    rng = np.random.default_rng(seed)
    groups = [np.arange(U)] if groups is None else groups
    assert sum(len(g) for g in groups) == U
    tb = []
    for i in range(0, n_boot, chunk):
        b = min(chunk, n_boot - i)
        sidx = rng.integers(0, S, (b, S))
        W = (sidx[:, :, None] == np.arange(S)).sum(1) / S          # (b, S) seed weights
        R = W @ D                                                  # (b, U)
        tot = np.zeros(b)
        for g in groups:
            uidx = g[rng.integers(0, len(g), (b, len(g)))]
            tot += np.take_along_axis(R, uidx, 1).sum(1)
        tb.append(tot / U)
    tb = np.concatenate(tb)
    ps = D.mean(1)
    sa, sb = A.mean(1), B.mean(1)
    nz = d[d != 0]
    rk = rankdata(np.abs(nz)) if len(nz) else np.zeros(0)
    w_sign = float(np.sign(rk[nz > 0].sum() - rk[nz < 0].sum()))   # direction of the rank sums
    return {"n_users": int(U), "n_seeds": int(S),
            "a_mean": float(A.mean()), "a_std": float(sa.std()),
            "b_mean": float(B.mean()), "b_std": float(sb.std()),
            "delta": float(d.mean()),
            "boot_ci": [float(x) for x in np.percentile(ub, [2.5, 97.5])],
            "boot_p": boot_p(ub),
            "w_p": float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0,
            "w_agree": bool(w_sign == np.sign(d.mean())),
            "two_ci": [float(x) for x in np.percentile(tb, [2.5, 97.5])],
            "two_p": boot_p(tb),
            "seeds_pos": int((ps > 0).sum()), "per_seed_delta": [float(x) for x in ps]}


def holm(ps: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m = len(ps)
    order = np.argsort(ps, kind="stable")
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = float(run)
    return adj


GATE_P = ("boot_p", "w_p", "two_p")


def add_holm(rows: list[dict], tag: str = "holm") -> None:
    """Correct each gate's p-values across ``rows`` (one family); stores row[tag] =
    {gate: adjusted p} and row[tag + '_grade']."""
    for g in GATE_P:
        for r, p in zip(rows, holm([r[g] for r in rows])):
            r.setdefault(tag, {})[g] = p
    for r in rows:
        r[tag + "_grade"] = grade([r[tag][g] for g in GATE_P], r["delta"],
                                  r.get("w_agree", True))
        r[tag + "_m"] = len(rows)


def raw_flags(r: dict) -> list[bool]:
    """Uncorrected gates, as in the paper's tables: both intervals exclude 0, Wilcoxon
    p < 0.05."""
    return [not (r["boot_ci"][0] <= 0 <= r["boot_ci"][1]),
            r["w_p"] < 0.05 and r.get("w_agree", True),
            not (r["two_ci"][0] <= 0 <= r["two_ci"][1])]


def grade(ps: list[float], delta: float, w_agree: bool = True) -> str:
    """``w_agree``: the Wilcoxon rank sums point the same way as the mean difference; a
    Wilcoxon test that is significant in the OTHER direction does not count as a gate
    for the mean's direction."""
    ok = [p < 0.05 for p in ps]
    ok[1] = ok[1] and w_agree
    if all(ok):
        return "confirmed (B higher)" if delta > 0 else "confirmed (A higher)"
    return "trend" if any(ok) else "n.s."


def raw_grade(r: dict) -> str:
    ok = raw_flags(r)
    if all(ok):
        return "confirmed (B higher)" if r["delta"] > 0 else "confirmed (A higher)"
    return "trend" if any(ok) else "n.s."


def fp(p: float) -> str:
    return f"{p:.2g}" if p >= 0.001 else f"{p:.1e}"


def ci(c) -> str:
    return f"[{c[0]:+.4f}, {c[1]:+.4f}]"


def wp(r: dict) -> str:
    """Wilcoxon p; a dagger marks rank sums pointing against the mean difference."""
    return fp(r["w_p"]) + ("" if r.get("w_agree", True) else "†")
