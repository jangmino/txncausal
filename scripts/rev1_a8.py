"""Revision-1 A8: the Wilcoxon p of the paired-comparison table by two code paths
(section 13.2; no training, existing test runs only).

  path O  the October tool: mvcp.compare.compare / matrix_gates -- every model's per-user
          value is averaged over seeds first (ladder._mean_over_seeds: Python's
          sum / n; matrix_gates: numpy mean), then the two averages are subtracted
  path R  scripts/rev1_stats.gates -- the per-seed differences are averaged (numpy mean)
Both call scipy.stats.wilcoxon(d) with its defaults on the 3,358 (or stratum) per-user
differences. A third column recomputes the test after rounding the differences to 12
decimals ("canonical"): values that are equal up to floating-point error become exactly
equal, so zeros are dropped and ties share a rank as the test intends.

    uv run python scripts/rev1_a8.py > results/rev1_katchers/reanalysis/A8.md
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
import rev1_stats as st  # noqa: E402
from rev1_reanalysis import K, PAIRS, R, SEEDS, TC, rec  # noqa: E402

from mvcp.compare import compare  # noqa: E402


def seq_mean(x: np.ndarray) -> np.ndarray:
    """Mean over seeds as ladder._mean_over_seeds computes it: Python's sum(...) / n
    (compensated summation since Python 3.12), not numpy's."""
    return np.array([sum(col) / len(col) for col in x.T.tolist()])


def wil(d: np.ndarray) -> dict:
    nz = d[d != 0]
    r = wilcoxon(d) if len(nz) else None
    return {"p": float(r.pvalue) if r else 1.0, "zeros": int((d == 0).sum()),
            "distinct_abs": int(len(np.unique(np.abs(nz))))}


def three(A: np.ndarray, B: np.ndarray, october: str) -> dict:
    """A, B: (seeds, users); A may have one row (BERT-NSP)."""
    if october == "compare":
        d_o = seq_mean(B) - seq_mean(A)
    else:                                   # matrix_gates: A tiled over B's seeds, numpy means
        d_o = B.mean(0) - np.tile(A.mean(0), (len(B), 1)).mean(0)
    d_r = (B - A).mean(0)
    for k in (9, 10, 11, 13):               # the canonical value does not hinge on the 12
        assert wil(np.round(d_r, k)) == wil(np.round(d_r, 12)), k
    return {"O": wil(d_o), "R": wil(d_r), "C": wil(np.round(d_r, 12)),
            "C_from_O": wil(np.round(d_o, 12)), "n": int(A.shape[1]),
            "max_abs_diff": float(np.abs(d_o - d_r).max()), "delta": float(d_r.mean())}


def sig4(p: float) -> str:
    return f"{p:.4g}" if p >= 1e-4 else f"{p:.3e}"


rows = []                                   # table 4's 21 rows, as in rev1_reanalysis.a3
S, G_, B_ = PAIRS["S"], PAIRS["G"], PAIRS["B"]


def add(lab: str, a: dict, b: dict, proto: str, stratum: str) -> None:
    k = st.STRATA[stratum](a)
    r = three(a["x"][proto]["ndcg@10"][:, k], b["x"][proto]["ndcg@10"][:, k], "compare")
    r["label"] = lab
    rows.append(r)


for i, s in enumerate(("overall", "novel", "repeat", "copurchase"), 1):
    add(f"S{i} · {s}", rec(S[0]), rec(S[1]), "full", s)
add("S5 · overall, unmasked", rec(S[0]), rec(S[1]), "full_nomask", "overall")
for pre, pr in (("G", G_), ("B", B_)):
    for i, s in enumerate(("overall", "novel", "copurchase"), 1):
        add(f"{pre}{i} · {s}", rec(pr[0]), rec(pr[1]), "full", s)
for lab in ("P1", "P2", "P3"):
    add(f"{lab} · overall", rec(PAIRS[lab][0]), rec(PAIRS[lab][1]), "full", "overall")
bert, tc = st.load(R / "phase4", "bert_nsp_sym_full", [0]), rec(TC)
for i, s in enumerate(("overall", "novel", "repeat", "copurchase"), 1):
    k = st.STRATA[s](tc)
    r = three(bert["x"]["full"]["ndcg@10"][:, k], tc["x"]["full"]["ndcg@10"][:, k], "matrix")
    r["label"] = f"N{i} · {s}"
    rows.append(r)
pub = st.load(R / "bl_katchers_pub", K[TC][1], SEEDS)
b3 = st.load(R / "phase4", "bert_nsp_sym", [0, 1, 2])
for i, s in enumerate(("overall", "novel", "repeat"), 5):
    k = st.STRATA[s](pub)
    r = three(b3["x"]["sampled"]["ndcg@10"][:, k].mean(0, keepdims=True),
              pub["x"]["sampled"]["ndcg@10"][:, k], "matrix")
    r["label"] = f"N{i} · {s}, 1:49"
    rows.append(r)

print("#### The 21 rows of the paired-comparison table — Wilcoxon p by the two code paths and the canonical computation (four significant digits)\n")
print("| row | n | Δ | October tool (O) | `rev1_stats` (R) | canonical (C: differences rounded to 12 decimals) "
      "| printed (.2g) O / R / C | zero differences O / R / C | distinct \\|differences\\| O / R / C "
      "| largest gap between the per-user differences of the two paths |")
print("|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    o, v, c = r["O"], r["R"], r["C"]
    assert r["C"] == r["C_from_O"], r["label"]      # rounding either path gives the same data
    show = [st.fp(x["p"]) for x in (o, v, c)]
    mark = "" if len(set(show)) == 1 else " **≠**"
    print(f"| {r['label']} | {r['n']:,} | {r['delta']:+.4f} | {sig4(o['p'])} | {sig4(v['p'])} "
          f"| {sig4(c['p'])} | {' / '.join(show)}{mark} "
          f"| {o['zeros']:,} / {v['zeros']:,} / {c['zeros']:,} "
          f"| {o['distinct_abs']:,} / {v['distinct_abs']:,} / {c['distinct_abs']:,} "
          f"| {r['max_abs_diff']:.1e} |")

# Holm verdicts of the Wilcoxon gate under each path (the registered families and table 4)
by = {r["label"].split(" ")[0]: r for r in rows}
print("\n#### Holm-corrected p of the Wilcoxon gate — by path (registered families · the 21 rows of the table)\n")
print("| family | row | Holm p: O | R | C | same side of 0.05 |")
print("|---|---|---|---|---|---|")
fams = {"Katcher's, symmetric control": ["S1"], "Katcher's, baselines": ["G1", "B1"], "Katcher's, decomposition": ["P1", "P2", "P3"],
        "the 21 rows of the table": [r["label"].split(" ")[0] for r in rows]}
for fam, labs in fams.items():
    adj = {k: st.holm([by[x][k]["p"] for x in labs]) for k in "ORC"}
    for i, x in enumerate(labs):
        ps = [adj[k][i] for k in "ORC"]
        same = len({p < 0.05 for p in ps}) == 1
        print(f"| {fam} | {x} | {sig4(ps[0])} | {sig4(ps[1])} | {sig4(ps[2])} "
              f"| {'same' if same else '**different**'} |")

# the October tool itself, as it was run (n_boot 2000), for the two rows in question
print("\n#### The October tool run again as it was (`mvcp.compare.compare`, n_boot 2000) — B1 · P1\n")
print("| row | W p computed now | value stored in October (`compare/*.json`) | equal | value of the re-implementation of path O |")
print("|---|---|---|---|---|")
for lab, d, a, b, old in (
        ("B1", "bl_katchers", K["BERT4Rec-T"][1], K[TC][1], "c1_P2.json"),
        ("P1", "abl_katchers", K["SASRec-T+FW"][1], K["SASRec variant+FW"][1], "c1_P1.json")):
    now = compare(R / d, a, b, SEEDS, 2000)
    head = lambda res: next(x for x in res["rows"]                        # noqa: E731
                            if x["protocol"] == "full" and x["stratum"] == "overall")
    saved = json.loads((R / d / "compare" / old).read_text())
    assert (saved["a"], saved["b"]) == (a, b), (lab, saved["a"], saved["b"])
    p_now, p_old = head(now)["w_p"], head(saved)["w_p"]
    print(f"| {lab} | {sig4(p_now)} | {sig4(p_old)} | {'same' if p_now == p_old else 'different'} "
          f"| {sig4(by[lab]['O']['p'])} |")
out = R / "rev1_katchers" / "reanalysis"
(out / "A8.json").write_text(json.dumps(rows, indent=1))
