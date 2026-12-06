"""Revision-1 X5: the main comparison on the new test users (the research plan
sections 4.4 and 6.4). Folds 1-4 are pooled (13,429 users); B - A = TxnCausal-T+FW minus
SASRec-T+FW at fixed hyperparameters, seeds 200-209 in every fold.

Gates on the pooled per-user differences (scripts/rev1_stats.py, n_boot 10,000): the user
bootstrap and Wilcoxon use the seed-averaged difference of each of the 13,429 users; the
two-level bootstrap redraws the seed numbers jointly across folds and the users inside
each fold. Family {F1 = all users, F2 = users with a co-purchase history}, masked NDCG@10,
Holm within the family. Everything else (unmasked protocol, other strata, per-fold values,
fold 0 = the existing test users) is descriptive.

    uv run python scripts/rev1_x5.py > results/rev1_fold1/../rev1_x5_report.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import rev1_stats as st  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--a", default="sasrec_final2_lr0.00025_d128_do0.5")
ap.add_argument("--b", default="txf_txn_causal_final2_lr0.00025_d128_do0.3")
ap.add_argument("--seeds", default="200-209")
ap.add_argument("--root", default="results")
ap.add_argument("--json", default="results/rev1_x5.json")
ap.add_argument("--metric", default="ndcg@10")
a = ap.parse_args()
seeds = st.parse_seeds(a.seeds)
FOLDS = (1, 2, 3, 4)
STRATA = ("overall", "copurchase", "novel", "repeat", "single_only")

A = {j: st.load(Path(a.root, f"rev1_fold{j}"), f"{a.a}_fold{j}", seeds) for j in FOLDS}
B = {j: st.load(Path(a.root, f"rev1_fold{j}"), f"{a.b}_fold{j}", seeds) for j in FOLDS}
for j in FOLDS:
    assert A[j]["seeds"] == seeds and B[j]["seeds"] == seeds, (j, A[j]["seeds"], B[j]["seeds"])
    assert np.array_equal(A[j]["users"], B[j]["users"])
allu = np.concatenate([A[j]["users"] for j in FOLDS])
assert len(set(allu.tolist())) == len(allu), "folds overlap"


def pooled(proto: str, stratum: str) -> dict:
    """Gates on the users of all folds in the stratum; folds are the bootstrap groups."""
    xa, xb, groups, off = [], [], [], 0
    for j in FOLDS:
        k = st.STRATA[stratum](A[j])
        xa.append(A[j]["x"][proto][a.metric][:, k])
        xb.append(B[j]["x"][proto][a.metric][:, k])
        groups.append(np.arange(off, off + int(k.sum())))
        off += int(k.sum())
    r = st.gates(np.concatenate(xa, 1), np.concatenate(xb, 1), groups=groups)
    r.update(protocol=proto, stratum=stratum)
    return r


def single(j: int, proto: str, stratum: str, ra=None, rb=None) -> dict:
    ra, rb = ra or A[j], rb or B[j]
    k = st.STRATA[stratum](ra)
    r = st.gates(ra["x"][proto][a.metric][:, k], rb["x"][proto][a.metric][:, k])
    r.update(protocol=proto, stratum=stratum, fold=j)
    return r


HEAD = ("| | n | SASRec-T+FW | TxnCausal-T+FW | Δ | relative | user CI95 | p(user) | Wilcoxon p "
        "| two-level CI95 | p(two-level) | seeds+ | uncorrected | Holm p (user / W / two-level) | after Holm |")
SEP = "|" + "---|" * (HEAD.count("|") - 1)


def row(lab: str, r: dict, tag: str = "holm", mark_only: bool = False) -> str:
    h = r[tag]
    g0, g1 = st.raw_grade(r), r[tag + "_grade"]
    if mark_only:
        fix = lambda g: ("gates pass" + ("" if r["delta"] > 0 else " (−)")  # noqa: E731
                         if g.startswith("confirmed") else g)
        g0, g1 = fix(g0), fix(g1)
    return (f"| {lab} | {r['n_users']:,} | {r['a_mean']:.4f} ± {r['a_std']:.4f} "
            f"| {r['b_mean']:.4f} ± {r['b_std']:.4f} | {r['delta']:+.4f} "
            f"| {r['delta'] / r['a_mean']:+.1%} | {st.ci(r['boot_ci'])} | {st.fp(r['boot_p'])} "
            f"| {st.wp(r)} | {st.ci(r['two_ci'])} | {st.fp(r['two_p'])} "
            f"| {r['seeds_pos']}/{r['n_seeds']} | {g0} "
            f"| {st.fp(h['boot_p'])} / {st.fp(h['w_p'])} / {st.fp(h['two_p'])} | {g1} |")


out = {"a": a.a, "b": a.b, "seeds": seeds, "metric": a.metric, "pooled": {}, "folds": {}}
P = {(p, s): pooled(p, s) for p in ("full", "full_nomask") for s in STRATA}
for proto in ("full", "full_nomask"):
    st.add_holm([P[proto, "overall"], P[proto, "copurchase"]], "fam")
print(f"#### Primary comparisons — the new test users, folds 1–4 pooled (seed {a.seeds}, {a.metric}, "
      "family = {F1, F2}, Holm within the family)\n")
print(HEAD.replace("| | n |", "| | protocol | n |"))
print(SEP + "---|")
for lab, s in (("F1 all users", "overall"), ("F2 users with a co-purchase history", "copurchase")):
    for proto in ("full", "full_nomask"):
        first = proto == "full"
        print(row(f"**{lab}**" if first else lab.split()[0], P[proto, s], "fam",
                  mark_only=not first).replace(" | ", f" | {st.LABEL[proto]} | ", 1))
print("\n(The verdict is the masked row. The unmasked row gives the values corrected for a family of the same size, for comparison. "
      "± is the standard deviation over seeds of the pooled mean)")
for proto in ("full", "full_nomask"):
    rows = [P[proto, s] for s in STRATA]
    st.add_holm(rows)
    print(f"\n#### By stratum — {st.LABEL[proto]}, pooled users (Holm within the {len(rows)} rows of this table; "
          "not a verdict)\n")
    print(HEAD)
    print(SEP)
    for s in STRATA:
        print(row(s, P[proto, s], mark_only=True))
    out["pooled"][proto] = {s: P[proto, s] for s in STRATA}

# per fold, plus fold 0 = the existing test users (seeds 100-119, results/beat)
a0 = st.load(Path(a.root, "beat"), a.a, range(100, 120))
b0 = st.load(Path(a.root, "beat"), a.b, range(100, 120))
for proto in ("full", "full_nomask"):
    for s in ("overall", "copurchase"):
        rows = [(f"fold {j}", single(j, proto, s)) for j in FOLDS]
        st.add_holm([r for _, r in rows])
        r0 = single(0, proto, s, a0, b0)
        st.add_holm([r0])
        print(f"\n#### By fold — {st.LABEL[proto]}, {s} (Holm within the four folds; not a verdict. "
              "Fold 0 is the existing runs on the original test users, seeds 100–119)\n")
        print(HEAD)
        print(SEP)
        print(row("fold 0 (original)", r0, mark_only=True))
        for lab, r in rows:
            print(row(lab, r, mark_only=True))
        out["folds"][f"{proto}|{s}"] = {"fold0": r0, **{lab: r for lab, r in rows}}

# training summary
print("\n#### Training summary\n")
print("| fold | model | runs | best epoch (median / max) | epochs run (max) | runs that reached the cap of 100 | "
      "masked validation NDCG@10 (best_val, mean) |")
print("|---|---|---|---|---|---|---|")
for j in FOLDS:
    for nm in (a.a, a.b):
        runs = [json.loads(Path(a.root, f"rev1_fold{j}", f"{nm}_fold{j}_seed{s}.json").read_text())
                for s in seeds]
        ep = [max(r["history"], key=lambda e: e["val_score"])["epoch"] for r in runs]
        ran = [r["history"][-1]["epoch"] for r in runs]
        print(f"| {j} | `{nm}` | {len(runs)} | {int(np.median(ep))} / {max(ep)} | {max(ran)} "
              f"| {sum(x >= 100 for x in ran)} | {np.mean([r['best_val'] for r in runs]):.4f} |")
Path(a.json).write_text(json.dumps(out, indent=1))
