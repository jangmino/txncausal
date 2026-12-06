"""Revision-1 X2: sensitivity to the final-target weight lambda, VALIDATION only
(section 6.3). lambda in {1, 1.5, 2, 3, 4} for SASRec
(128 / 0.5 / 2.5e-4) and TxnCausal (128 / 0.3 / 2.5e-4), val seeds 0-9; lambda = 1 and 2
are the existing val runs. Prints, per model, the val mean +- seed std for each lambda and
the paired change from lambda = 1, and for each lambda the difference TxnCausal - SASRec
with the three gates (descriptive: this is the selection split, and nothing is selected
here -- the main models keep lambda = 2).

    uv run python scripts/rev1_x2.py > results/rev1_katchers/reports/x2.md
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import rev1_stats as st  # noqa: E402

D = Path("results/rev1_katchers")
SEEDS = list(range(10))
LAM = ("1", "1.5", "2", "3", "4")
HP = {"sasrec": "_lr0.00025_d128_do0.5", "txf_txn_causal": "_lr0.00025_d128_do0.3"}
LABEL = {"sasrec": "SASRec-T", "txf_txn_causal": "TxnCausal-T"}


def name(model: str, lam: str) -> str:
    return model + ("" if lam == "1" else f"_final{lam}") + HP[model]


R = {(m, lam): st.load(D, name(m, lam), SEEDS, "val") for m in HP for lam in LAM}
for k, r in R.items():
    assert r["seeds"] == SEEDS, (k, r["seeds"])
strata = ("overall", "novel", "repeat", "copurchase")
out = {}
print("#### Validation scores by λ (Katcher's, 3,358 validation users, seeds 0–9, NDCG@10, mean ± seed standard deviation)\n")
print("| model | λ | masked overall | novel | repeat | copurchase | unmasked overall "
      "| copurchase | best epoch (median) | runs that reached the cap of 100 | Δ against λ = 1 (masked overall) "
      "| two-level CI95 | seeds+ |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for m in HP:
    for lam in LAM:
        r = R[m, lam]
        v = lambda p, s: r["x"][p]["ndcg@10"][:, st.STRATA[s](r)].mean(1)   # noqa: E731
        runs = [json.loads((D / f"{name(m, lam)}_val_seed{s}.json").read_text()) for s in SEEDS]
        ep = [max(x["history"], key=lambda e: e["val_score"])["epoch"] for x in runs]
        cap = sum(x["history"][-1]["epoch"] >= 100 for x in runs)
        if lam == "1":
            d = "— | — | —"
        else:
            g = st.gates(R[m, "1"]["x"]["full"]["ndcg@10"], r["x"]["full"]["ndcg@10"])
            out[f"{m}|fw{lam}"] = g
            d = f"{g['delta']:+.4f} | {st.ci(g['two_ci'])} | {g['seeds_pos']}/10"
        b = "**" if lam == "2" else ""
        print(f"| {LABEL[m]} | {b}{lam}{b} | "
              + " | ".join(f"{v('full', s).mean():.4f} ± {v('full', s).std():.4f}" for s in strata)
              + f" | {v('full_nomask', 'overall').mean():.4f} ± {v('full_nomask', 'overall').std():.4f}"
              + f" | {v('full_nomask', 'copurchase').mean():.4f} | {int(np.median(ep))} | {cap} | {d} |")
print("\n#### `TxnCausal − SASRec` at each λ (same λ, validation, seeds 0–9; not a verdict — this is the "
      "split used for selection)\n")
print("| λ | protocol | stratum | n | SASRec | TxnCausal | Δ | user CI95 | Wilcoxon p | two-level CI95 "
      "| seeds+ |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for lam in LAM:
    for proto in ("full", "full_nomask"):
        for s in ("overall", "copurchase"):
            a, b = R["sasrec", lam], R["txf_txn_causal", lam]
            k = st.STRATA[s](a)
            g = st.gates(a["x"][proto]["ndcg@10"][:, k], b["x"][proto]["ndcg@10"][:, k])
            out[f"arch|{lam}|{proto}|{s}"] = g
            print(f"| {lam} | {st.LABEL[proto]} | {s} | {g['n_users']:,} | {g['a_mean']:.4f} "
                  f"| {g['b_mean']:.4f} | {g['delta']:+.4f} | {st.ci(g['boot_ci'])} "
                  f"| {st.wp(g)} | {st.ci(g['two_ci'])} | {g['seeds_pos']}/10 |")
(D / "compare").mkdir(exist_ok=True)
(D / "compare" / "rev1_x2.json").write_text(json.dumps(out, indent=1))
