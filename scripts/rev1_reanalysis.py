"""Revision-1 re-analysis A1-A7 of the EXISTING test runs (the research plan
section 6.1; no training). Reads the earlier result folders (read only) and writes
markdown parts to results/rev1_katchers/reanalysis/ and small tables to
tables/.

    uv run python scripts/rev1_reanalysis.py --parts A1,A2,A3,A4,A5,A6,A7

Gates, bootstrap p-values and Holm: scripts/rev1_stats.py (n_boot 10,000). The seed
standard deviation is the population one (ddof 0), as in every earlier report; the sample
one is 1.026 times larger at 20 seeds.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import rev1_stats as st  # noqa: E402

R = Path("results")
SEEDS = list(range(100, 120))
# label -> (folder, result name)
K = {
    "GRU4Rec-T": ("bl_katchers", "gru4rec_lr0.0005_d256_do0.3"),
    "GRU4Rec-T+FW": ("bl_katchers", "gru4rec_final2_lr0.0005_d256_do0.3"),
    "BERT4Rec-T": ("bl_katchers", "bert4rec_lr0.001_d256_do0.5_mp0.4"),
    "BERT4Rec-T+FW": ("bl_katchers", "bert4rec_final2_lr0.001_d256_do0.5_mp0.4"),
    "SASRec-T": ("beat", "sasrec_lr0.00025_d128_do0.5"),
    "SASRec-T+FW": ("beat", "sasrec_final2_lr0.00025_d128_do0.5"),
    "TxnCausal-T": ("beat", "txf_txn_causal_lr0.00025_d128_do0.3"),
    "TxnCausal-T+FW": ("beat", "txf_txn_causal_final2_lr0.00025_d128_do0.3"),
    "SASRec variant": ("abl_katchers", "sasrec_txnpos_lr0.00025_d128_do0.3"),
    "SASRec variant+FW": ("abl_katchers", "sasrec_txnpos_final2_lr0.00025_d128_do0.3"),
    "TxnCausal variant": ("abl_katchers", "txf_txn_causal_itempos_lr0.00025_d128_do0.5"),
    "TxnCausal variant+FW": ("abl_katchers",
                          "txf_txn_causal_itempos_final2_lr0.00025_d128_do0.5"),
    "BERT4Rec variant": ("abl_katchers", "bert4rec_txnpos_lr0.0005_d128_do0.3_mp0.4"),
    "BERT4Rec variant+FW": ("abl_katchers",
                         "bert4rec_txnpos_final2_lr0.0005_d128_do0.3_mp0.4"),
}
MAIN = ("GRU4Rec-T+FW", "BERT4Rec-T", "SASRec-T+FW", "TxnCausal-T+FW")   # table 3
TC = "TxnCausal-T+FW"
# table 4's blocks: label -> (A, B); every row is B - A
PAIRS = {"S": ("SASRec-T+FW", TC), "G": ("GRU4Rec-T+FW", TC), "B": ("BERT4Rec-T", TC),
         "P1": ("SASRec-T+FW", "SASRec variant+FW"), "P2": ("SASRec variant+FW", TC),
         "P3": ("BERT4Rec variant", TC)}
IA = {  # Instacart all departments (table 8); primary protocol = unmasked
    "GRU4Rec-T+FW": ("bl_instacart_all", "gru4rec_final2_lr0.002_d1024_do0.5"),
    "BERT4Rec-T": ("bl_instacart_all", "bert4rec_lr0.002_d256_do0.3_mp0.2"),
    "SASRec-T+FW": ("instacart_all", "sasrec_final2_lr0.001_d512_do0.3"),
    "TxnCausal-T+FW": ("instacart_all", "txf_txn_causal_final2_lr0.002_d512_do0.1"),
}
OUT = R / "rev1_katchers" / "reanalysis"
TAB = Path("tables")
_cache: dict = {}


def rec(label: str, table=K) -> dict:
    key = (id(table), label)
    if key not in _cache:
        d, n = table[label]
        _cache[key] = st.load(R / d, n, SEEDS)
        assert _cache[key]["seeds"] == SEEDS, (label, _cache[key]["seeds"])
    return _cache[key]


def g(a: dict, b: dict, proto: str, stratum="overall", metric="ndcg@10", mask=None) -> dict:
    keep = st.STRATA[stratum](a) if mask is None else mask
    assert np.array_equal(a["users"], b["users"])
    out = st.gates(a["x"][proto][metric][:, keep], b["x"][proto][metric][:, keep])
    out.update(protocol=proto, stratum=stratum, metric=metric)
    return out


def ms(r: dict, proto: str, stratum: str, metric="ndcg@10", mask=None) -> tuple[float, float]:
    keep = st.STRATA[stratum](r) if mask is None else mask
    per_seed = r["x"][proto][metric][:, keep].mean(1)
    return float(per_seed.mean()), float(per_seed.std())


def row(lab: str, r: dict, holm_tag: str | None = "holm", primary: bool = False) -> str:
    """One comparison row. Only a registered primary comparison is graded "confirmed"; every
    other row that passes all three gates is marked "gates pass" (plan section 1)."""
    def word(g: str) -> str:
        if primary or not g.startswith("confirmed"):
            return g
        return "gates pass" + ("" if r["delta"] > 0 else " (−)")
    rel = r["delta"] / r["a_mean"] if r["a_mean"] else float("nan")
    s = (f"| {lab} | {r['n_users']:,} | {r['a_mean']:.4f} | {r['b_mean']:.4f} "
         f"| {r['delta']:+.4f} | {rel:+.1%} | {st.ci(r['boot_ci'])} | {st.fp(r['boot_p'])} "
         f"| {st.wp(r)} | {st.ci(r['two_ci'])} | {st.fp(r['two_p'])} "
         f"| {r['seeds_pos']}/{r['n_seeds']} | {word(st.raw_grade(r))} |")
    if holm_tag:
        h = r[holm_tag]
        s += (f" {st.fp(h['boot_p'])} / {st.fp(h['w_p'])} / {st.fp(h['two_p'])} "
              f"| {word(r[holm_tag + '_grade'])} |")
    return s


HEAD = ("| comparison (B − A) | n | A | B | Δ | relative | user CI95 | p(user) | Wilcoxon p "
        "| two-level CI95 | p(two-level) | seeds+ | uncorrected |")
HEAD_H = HEAD + " Holm p (user / W / two-level) | after Holm |"


def sep(h: str) -> str:
    return "|" + "---|" * (h.count("|") - 1)


def write(name: str, lines: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.md").write_text("\n".join(lines) + "\n")
    print(f"[{name}] {len(lines)} lines -> {OUT / (name + '.md')}", flush=True)


# ------------------------------------------------------------------ A1 + A2
def a1_a2() -> None:
    L = ["### A1 · A2 — every model × every stratum, both protocols (Katcher's test, seeds 100–119, NDCG@10, "
         "mean ± seed standard deviation)", ""]
    strata = ("overall", "novel", "repeat", "copurchase", "single_only")
    base = rec(TC)
    n = {s: int(st.STRATA[s](base).sum()) for s in strata}
    for proto in ("full", "full_nomask"):
        L += [f"**{st.LABEL[proto]}**", "",
              "| model | " + " | ".join(f"{s} ({n[s]:,})" for s in strata) + " |",
              "|---|" + "---|" * len(strata)]
        for lab in K:
            r = rec(lab)
            cells = [ms(r, proto, s) for s in strata]
            b = "**" if lab in MAIN else ""
            L.append(f"| {b}{lab}{b} | " + " | ".join(f"{m:.4f} ± {s:.4f}" for m, s in cells)
                     + " |")
        L.append("")
    # BERT-NSP (one run, masked protocol only) and the no-training rules
    bert = st.load(R / "phase4", "bert_nsp_sym_full", [0])
    L += ["**Single runs · rules without training** (no seeds. The per-user records of BERT-NSP have no unmasked "
          "scores)", "",
          "| model | protocol | overall | novel | repeat | copurchase |", "|---|---|---|---|---|---|",
          "| BERT-NSP (retrained, seed 0) | masked | " + " | ".join(
              f"{ms(bert, 'full', s)[0]:.4f}" for s in strata[:4]) + " |"]
    rules = json.loads((R / "bl_katchers" / "baselines.json").read_text())
    for key, nm in (("test/pop/-", "popularity"), ("test/persfreq/full", "personal frequency → recency → popularity"),
                    ("test/histfirst/full", "history first"), ("test/lastfirst/window", "most recent first")):
        if key not in rules:
            continue
        v = rules[key]
        for proto, k in (("masked", "full_catalog"), ("unmasked", "full_nomask")):
            if k in v:
                L.append(f"| {nm} | {proto} | " + " | ".join(
                    f"{v[k][s]['ndcg@10']:.4f}" if s in v[k] else "—" for s in strata[:4]) + " |")
    L.append("")
    # paired comparisons under both protocols
    for proto in ("full", "full_nomask"):
        rows = []
        for lab, (a, b) in PAIRS.items():
            for s in ("overall", "novel", "repeat", "copurchase"):
                r = g(rec(a), rec(b), proto, s)
                r["label"] = f"{lab} {s} · {a} → {b}"
                rows.append(r)
        st.add_holm(rows)
        L += [f"**Paired comparisons — {st.LABEL[proto]}** (Holm within the {len(rows)} rows of this table)", "",
              HEAD_H, sep(HEAD_H)] + [row(r["label"], r) for r in rows] + [""]
        (OUT / f"A1_pairs_{proto}.json").write_text(json.dumps(rows, indent=1))
    write("A1_A2", L)
    # seed-level CSV (A2)
    TAB.mkdir(parents=True, exist_ok=True)
    with open(TAB / "seed_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        mets = ["ndcg@10", "ndcg@5", "ndcg@20", "recall@10", "recall@20", "mrr"]
        w.writerow(["dataset", "model", "result_name", "seed", "protocol", "stratum", "n_users",
                    *mets, "best_epoch", "epochs_run"])
        for ds, table in (("katchers", K), ("instacart_all", IA)):
            for lab, (d, name) in table.items():
                for s in SEEDS:
                    j = json.loads((R / d / f"{name}_seed{s}.json").read_text())
                    ep = max(j["history"], key=lambda e: e["val_score"])["epoch"]
                    for proto in st.PROTOS:
                        for stn, v in j[st.KEY[proto]].items():
                            if not v.get("n"):
                                continue
                            w.writerow([ds, lab, name, s, proto, stn, v["n"],
                                        *[f"{v[m]:.6f}" for m in mets], ep,
                                        j["history"][-1]["epoch"]])
    print("[A2] tables/seed_results.csv", flush=True)


# ------------------------------------------------------------------ A3
def a3() -> None:
    L = ["### A3 — Holm correction of the earlier confirmatory experiments (a p-value per gate, n_boot 10,000)", ""]
    fam = {}
    fam["Katcher's, symmetric control (family 1)"] = [("S1", g(rec("SASRec-T+FW"), rec(TC), "full"))]
    fam["Katcher's, baselines (family 2)"] = [("G1", g(rec("GRU4Rec-T+FW"), rec(TC), "full")),
                              ("B1", g(rec("BERT4Rec-T"), rec(TC), "full"))]
    fam["Katcher's, decomposition (family 3)"] = [(lab, g(rec(PAIRS[lab][0]), rec(PAIRS[lab][1]), "full"))
                            for lab in ("P1", "P2", "P3")]
    ia = lambda a: g(rec(a, IA), rec(TC, IA), "full_nomask")   # noqa: E731
    fam["Instacart, all departments: SASRec (family 1, unmasked)"] = [("I-S", ia("SASRec-T+FW"))]
    fam["Instacart, all departments: baselines (family 2, unmasked)"] = [("I-G", ia("GRU4Rec-T+FW")),
                                                  ("I-B", ia("BERT4Rec-T"))]
    L += ["**One family per registered experiment**", "", HEAD_H, sep(HEAD_H)]
    every = []
    for name, rows in fam.items():
        st.add_holm([r for _, r in rows])
        L.append(f"| *{name}* |" + " |" * (HEAD_H.count("|") - 2))
        for lab, r in rows:
            L.append(row(lab, r, primary=True))
            every.append((lab, r))
    L.append("")
    # sensitivity: wider families
    kat = [(lab, dict(r)) for lab, r in every if not lab.startswith("I-")]
    allr = [(lab, dict(r)) for lab, r in every]
    for title, rows in (("The six primary comparisons on Katcher's as one family (sensitivity)", kat),
                        ("The nine primary comparisons on both datasets as one family (sensitivity)", allr)):
        st.add_holm([r for _, r in rows], "wide")
        L += [f"**{title}**", "", "| | Δ | Holm p (user / W / two-level) | after Holm |", "|---|---|---|---|"]
        for lab, r in rows:
            h = r["wide"]
            L.append(f"| {lab} | {r['delta']:+.4f} | {st.fp(h['boot_p'])} / {st.fp(h['w_p'])} "
                     f"/ {st.fp(h['two_p'])} | {r['wide_grade']} |")
        L.append("")
    (OUT / "A3_families.json").write_text(json.dumps(
        {name: [{"label": lab, **r} for lab, r in rows] for name, rows in fam.items()}, indent=1))

    # table 4: all 21 rows as one family
    t4 = []
    S, G_, B_ = PAIRS["S"], PAIRS["G"], PAIRS["B"]
    for i, s in enumerate(("overall", "novel", "repeat", "copurchase"), 1):
        t4.append((f"S{i} SASRec-T+FW · {s}", g(rec(S[0]), rec(S[1]), "full", s)))
    t4.append(("S5 SASRec-T+FW · overall, unmasked", g(rec(S[0]), rec(S[1]), "full_nomask")))
    for pre, pr in (("G", G_), ("B", B_)):
        for i, s in enumerate(("overall", "novel", "copurchase"), 1):
            t4.append((f"{pre}{i} {pr[0]} · {s}", g(rec(pr[0]), rec(pr[1]), "full", s)))
    for lab in ("P1", "P2", "P3"):
        t4.append((f"{lab} {PAIRS[lab][0]} → {PAIRS[lab][1]} · overall",
                   g(rec(PAIRS[lab][0]), rec(PAIRS[lab][1]), "full")))
    bert = st.load(R / "phase4", "bert_nsp_sym_full", [0])
    tc = rec(TC)
    assert np.array_equal(bert["users"], tc["users"])
    for i, s in enumerate(("overall", "novel", "repeat", "copurchase"), 1):
        r = g(bert, tc, "full", s)
        t4.append((f"N{i} BERT-NSP · {s}", r))
    pub = st.load(R / "bl_katchers_pub", K[TC][1], SEEDS)
    b3 = st.load(R / "phase4", "bert_nsp_sym", [0, 1, 2])
    assert np.array_equal(b3["users"], pub["users"])
    for i, s in enumerate(("overall", "novel", "repeat"), 5):
        keep = st.STRATA[s](pub)
        r = st.gates(b3["x"]["sampled"]["ndcg@10"][:, keep].mean(0, keepdims=True),
                     pub["x"]["sampled"]["ndcg@10"][:, keep])
        t4.append((f"N{i} BERT-NSP · {s}, 1:49", r))
    st.add_holm([r for _, r in t4])
    L += [f"**The {len(t4)} rows of the paired-comparison table as one family** (the stratum rows corrected inside the table. Every row is "
          "`TxnCausal-T+FW − that model`; only P1 is `SASRec variant − SASRec`)", "",
          HEAD_H, sep(HEAD_H)] + [row(lab, r) for lab, r in t4] + [""]
    (OUT / "A3_table4.json").write_text(json.dumps([{"label": lab, **r} for lab, r in t4],
                                                   indent=1))
    # table 5: 12 cells
    t5 = []
    for cell in ("cop_novel", "cop_repeat", "single_novel", "single_repeat"):
        for a in ("GRU4Rec-T+FW", "BERT4Rec-T", "SASRec-T+FW"):
            t5.append((f"{cell} · {a}", g(rec(a), tc, "full", cell)))
    st.add_holm([r for _, r in t5])
    L += [f"**The {len(t5)} cells of the four-cell table as one family** (`TxnCausal-T+FW − that model`, masked. "
          "cop = co-purchase history, single = single-item transactions only, novel = first-time target)", "",
          HEAD_H, sep(HEAD_H)] + [row(lab, r) for lab, r in t5] + [""]
    (OUT / "A3_table5.json").write_text(json.dumps([{"label": lab, **r} for lab, r in t5],
                                                   indent=1))
    # table 8 (Instacart) strata, descriptive: overall + three recency strata x three baselines
    t8 = []
    tci = rec(TC, IA)
    ex = lambda nm: np.array([nm in e for e in tci["extra"]])   # noqa: E731
    masks = {"overall": np.ones(len(tci["users"]), bool), "previous": ex("r1_in_last"),
             "earlier": ex("r1_before"), "first-time": ~tci["repeat"]}
    for a in ("GRU4Rec-T+FW", "BERT4Rec-T", "SASRec-T+FW"):
        for s, mk in masks.items():
            t8.append((f"{a} · {s}", g(rec(a, IA), tci, "full_nomask", s, mask=mk)))
    st.add_holm([r for _, r in t8])
    L += [f"**The {len(t8)} rows of the Instacart table as one family** (`TxnCausal-T+FW − that model`, "
          "unmasked)", "", HEAD_H, sep(HEAD_H)] + [row(lab, r) for lab, r in t8] + [""]
    (OUT / "A3_table8.json").write_text(json.dumps([{"label": lab, **r} for lab, r in t8],
                                                   indent=1))
    write("A3", L)


# ------------------------------------------------------------------ A4
def a4() -> None:
    mets = ("ndcg@10", "recall@10", "mrr", "ndcg@5", "ndcg@20")
    strata = ("overall", "novel", "repeat", "copurchase")
    L = ["### A4 — Secondary metrics (Katcher's test, seeds 100–119). NDCG@10 is the pre-registered primary metric; "
         "the others are secondary", ""]
    for proto in ("full", "full_nomask"):
        L += [f"**Absolute values — {st.LABEL[proto]}** (mean ± seed standard deviation)", "",
              "| model | stratum | " + " | ".join(mets) + " |", "|---|---|" + "---|" * len(mets)]
        for lab in MAIN:
            for s in strata:
                L.append(f"| {lab} | {s} | " + " | ".join(
                    "{:.4f} ± {:.4f}".format(*ms(rec(lab), proto, s, m)) for m in mets) + " |")
        L.append("")
    out = {}
    for lab in ("S", "G", "B"):
        a, b = PAIRS[lab]
        for proto in ("full", "full_nomask"):
            rows = []
            for m in mets:
                for s in strata:
                    r = g(rec(a), rec(b), proto, s, m)
                    r["label"] = f"{m} · {s}"
                    rows.append(r)
            st.add_holm(rows)
            out[f"{lab}_{proto}"] = rows
            L += [f"**{b} − {a}, {st.LABEL[proto]}** (Holm within the {len(rows)} rows of this table)", "",
                  HEAD_H, sep(HEAD_H)] + [row(r["label"], r) for r in rows] + [""]
    (OUT / "A4.json").write_text(json.dumps(out, indent=1))
    write("A4", L)


# ------------------------------------------------------------------ A5
def a5() -> None:
    a, b = rec("SASRec-T+FW"), rec(TC)
    edges = [-np.inf, -0.5, -0.1, -0.01, 0.0, 0.01, 0.1, 0.5, np.inf]
    names = ["≤ −0.5", "(−0.5, −0.1]", "(−0.1, −0.01]", "(−0.01, 0)", "= 0", "(0, 0.01)",
             "[0.01, 0.1)", "[0.1, 0.5)", "≥ 0.5"]
    qs = (1, 5, 10, 25, 50, 75, 90, 95, 99)
    strata = ("overall", "novel", "repeat", "copurchase", "single_only")
    L = ["### A5 — Distribution of the per-user differences of S1 (`TxnCausal-T+FW − SASRec-T+FW`; Katcher's test, "
         "per user the difference of the 20-seed means, NDCG@10)", ""]
    TAB.mkdir(parents=True, exist_ok=True)
    hist_rows = []
    for proto in ("full", "full_nomask"):
        L += [f"**{st.LABEL[proto]}**", "",
              "| stratum | n | SASRec | TxnCausal | Δ | relative gain | users better | users tied | users worse "
              "| users with both scores 0 | standard deviation of the per-user Δ |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        D = {}
        for s in strata:
            k = st.STRATA[s](a)
            xa, xb = a["x"][proto]["ndcg@10"][:, k].mean(0), b["x"][proto]["ndcg@10"][:, k].mean(0)
            d = xb - xa
            D[s] = d
            n = len(d)
            L.append(f"| {s} | {n:,} | {xa.mean():.4f} | {xb.mean():.4f} | {d.mean():+.4f} "
                     f"| {d.mean() / xa.mean():+.1%} | {(d > 0).sum():,} ({(d > 0).mean():.1%}) "
                     f"| {(d == 0).sum():,} ({(d == 0).mean():.1%}) "
                     f"| {(d < 0).sum():,} ({(d < 0).mean():.1%}) "
                     f"| {((xa == 0) & (xb == 0)).sum():,} | {d.std():.4f} |")
        L += ["", "| stratum | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for s in strata:
            d = D[s]
            c = [int(((d > lo) & (d <= hi)).sum()) for lo, hi in zip(edges[:-1], edges[1:])]
            # split the two bins around zero into <0, =0, >0 exactly
            c = [int((d <= -0.5).sum()), int(((d > -0.5) & (d <= -0.1)).sum()),
                 int(((d > -0.1) & (d <= -0.01)).sum()), int(((d > -0.01) & (d < 0)).sum()),
                 int((d == 0).sum()), int(((d > 0) & (d < 0.01)).sum()),
                 int(((d >= 0.01) & (d < 0.1)).sum()), int(((d >= 0.1) & (d < 0.5)).sum()),
                 int((d >= 0.5).sum())]
            assert sum(c) == len(d)
            L.append(f"| {s} | " + " | ".join(f"{x:,}" for x in c) + " |")
        L += ["", "| stratum | " + " | ".join(f"{q}%" for q in qs) + " |", "|---|" + "---|" * len(qs)]
        for s in strata:
            L.append(f"| {s} | " + " | ".join(f"{x:+.4f}" for x in np.percentile(D[s], qs)) + " |")
        L.append("")
        bins = np.round(np.arange(-1.0, 1.0001, 0.02), 2)
        for s in strata:
            h, _ = np.histogram(D[s], bins=bins)
            hist_rows += [[proto, s, f"{lo:.2f}", f"{hi:.2f}", int(c)]
                          for lo, hi, c in zip(bins[:-1], bins[1:], h)]
    with open(TAB / "s1_user_delta_hist.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["protocol", "stratum", "bin_lo", "bin_hi", "n_users"])
        w.writerows(hist_rows)
    L += ["(Histogram data: `tables/s1_user_delta_hist.csv` — bins of width 0.02; "
          "a bin is [lo, hi), and only the last bin includes its right end)"]
    write("A5", L)


# ------------------------------------------------------------------ A6
def history_features() -> dict:
    """user_idx -> features of the test users' histories (from the data bundle)."""
    from mvcp.pipeline import load_bundle
    b = load_bundle("data")
    out = {}
    for u, s in b.seqs["test"].items():
        size: dict[int, int] = {}
        for t in s.txn_ids:
            size[t] = size.get(t, 0) + 1
        sizes = list(size.values())
        out[u] = {"n_cop_txn": sum(x >= 2 for x in sizes), "max_txn": max(sizes),
                  "cop_frac": sum(x for x in sizes if x >= 2) / len(s.items),
                  "n_txn": len(sizes), "n_items": len(s.items)}
    return out


def a6() -> None:
    a, b = rec("SASRec-T+FW"), rec(TC)
    feats = history_features()
    f = {k: np.array([feats[int(u)][k] for u in a["users"]]) for k in
         ("n_cop_txn", "max_txn", "cop_frac", "n_txn")}
    assert np.array_equal(f["n_cop_txn"] > 0, a["cop"]), "copurchase flag mismatch"
    assert np.array_equal(f["n_txn"], a["n_txn"])
    tables = {
        "Number of co-purchase transactions": [("0", f["n_cop_txn"] == 0), ("1", f["n_cop_txn"] == 1),
                               ("2", f["n_cop_txn"] == 2), ("3+", f["n_cop_txn"] >= 3)],
        "Size of the largest transaction": [("1", f["max_txn"] == 1), ("2", f["max_txn"] == 2),
                                 ("3", f["max_txn"] == 3), ("4+", f["max_txn"] >= 4)],
        "Share of history items bought in a co-purchase": [("0", f["cop_frac"] == 0),
                                  ("(0, 0.5]", (f["cop_frac"] > 0) & (f["cop_frac"] <= 0.5)),
                                  ("(0.5, 1)", (f["cop_frac"] > 0.5) & (f["cop_frac"] < 1)),
                                  ("1", f["cop_frac"] == 1)],
        "Number of transactions in the history": [("1–2", f["n_txn"] <= 2), ("3–5", (f["n_txn"] >= 3) & (f["n_txn"] <= 5)),
                             ("6+", f["n_txn"] >= 6)],
    }
    L = ["### A6 — The difference of S1 (`TxnCausal-T+FW − SASRec-T+FW`) by the structure of the history "
         "(Katcher's test, NDCG@10). **Post hoc** — the bins were fixed before the results were computed "
         "and the comparisons are not registered", ""]
    out = {}
    for proto in ("full", "full_nomask"):
        for title, bins in tables.items():
            rows = []
            for name, mk in bins:
                assert mk.sum() > 0, (title, name)
                r = g(a, b, proto, name, mask=mk)
                r["label"] = name
                r["repeat_share"] = float(a["repeat"][mk].mean())
                rows.append(r)
            assert sum(r["n_users"] for r in rows) == len(a["users"])
            st.add_holm(rows)
            out[f"{title}|{proto}"] = rows
            L += [f"**{title} — {st.LABEL[proto]}** (Holm within the {len(rows)} rows of this table)", "",
                  HEAD_H + " share of repeat targets |", sep(HEAD_H + " x |")]
            L += [row(r["label"], r) + f" {r['repeat_share']:.1%} |" for r in rows] + [""]
    (OUT / "A6.json").write_text(json.dumps(out, indent=1))
    # also Recall@10 for the first split (the 'no benefit' condition in hit-rate terms)
    L += ["**Number of co-purchase transactions, by Recall@10 (a secondary metric) — masked**", "", HEAD, sep(HEAD)]
    for name, mk in tables["Number of co-purchase transactions"]:
        L.append(row(name, g(a, b, "full", name, "recall@10", mask=mk), None))
    L.append("")
    write("A6", L)


# ------------------------------------------------------------------ A7
def a7() -> None:
    from mvcp.pipeline import load_bundle
    from mvcp.utils.config import load_config
    L = ["### A7 — Users whose history exceeds the input window", ""]
    b = load_bundle("data")
    L += ["**Katcher's** (input window = the latest 64 items)", "",
          "| split | users | largest number of history items | users above 64 |", "|---|---|---|---|"]
    for sp in ("train", "val", "test"):
        n = [len(s.items) for s in b.seqs[sp].values()]
        L.append(f"| {sp} | {len(n):,} | {max(n)} | {sum(x > 64 for x in n)} |")
    L.append("")
    for ds in ("instacart_all",):
        cfg = load_config(f"configs/data/{ds}.yaml")
        d = Path(cfg["data_dir"])
        split = json.loads((d / "split.json").read_text())
        hist = json.loads((d / "user_item_history.json").read_text())
        mo, mi = cfg["max_orders"], cfg["max_seq_len"]
        L += [f"**Instacart, all departments** (input window = the latest {mo} transactions · {mi} items, "
              "cut at transaction boundaries only; the newest transaction is always kept)", "",
              f"| split | users | largest size of the newest transaction | users whose newest transaction exceeds {mi} "
              f"| users with any transaction above {mi} | users with more than {mo} transactions "
              f"| users with more than {mi} history items | users whose older transactions are cut by the window |",
              "|---|---|---|---|---|---|---|---|"]
        from mvcp.data.instacart import _window
        for sp in ("train", "val", "test"):
            us = split[sp]
            last = [len(hist[str(u)][-1]) for u in us]
            anybig = sum(any(len(o) > mi for o in hist[str(u)]) for u in us)
            cut = sum(len(_window(hist[str(u)], mo, mi)) < len(hist[str(u)]) for u in us)
            L.append(f"| {sp} | {len(us):,} | {max(last)} | {sum(x > mi for x in last)} "
                     f"| {anybig} | {sum(len(hist[str(u)]) > mo for u in us):,} "
                     f"| {sum(sum(len(o) for o in hist[str(u)]) > mi for u in us):,} "
                     f"| {cut:,} ({cut / len(us):.1%}) |")
        L.append("")
    write("A7", L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="A1,A3,A4,A5,A6,A7")
    parts = ap.parse_args().parts.split(",")
    OUT.mkdir(parents=True, exist_ok=True)      # a fresh checkout has no results/rev1_katchers
    for name, fn in (("A1", a1_a2), ("A2", a1_a2), ("A3", a3), ("A4", a4), ("A5", a5),
                     ("A6", a6), ("A7", a7)):
        if name in parts and not (name == "A2" and "A1" in parts):
            fn()
