"""Revision-1 paired comparisons with Holm (section 1):
absolute values, the registered primary comparisons as one Holm family, the secondary
comparisons, and per protocol a stratum table corrected inside the table.

    uv run python scripts/rev1_compare.py --dir results/rev1_katchers --seeds 100-119 \
        --tag x1 --pairs "C1=<A>:<B>,C2=<A>:<B>,C3=<A>:<B>" --primary C1,C2

A result name followed by @SEEDS (e.g. tifuknn@0) is read at those seeds instead -- a
deterministic method's single run, paired with every seed of the other model (the
two-level interval then carries the other model's seed variance only).
Gates, bootstrap p-values, Holm and grades: scripts/rev1_stats.py (n_boot 10,000).
The verdict of a primary comparison is its masked overall row after Holm within the
family; every other row is descriptive ("gates pass" at most).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import rev1_stats as st  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--pairs", required=True, help="csv of LABEL=a_name:b_name (B - A)")
ap.add_argument("--primary", default="", help="csv of the labels forming the Holm family")
ap.add_argument("--seeds", required=True)
ap.add_argument("--split", choices=("test", "val"), default="test")
ap.add_argument("--dir", default="results/rev1_katchers")
ap.add_argument("--tag", required=True)
ap.add_argument("--strata", default="overall,novel,repeat,copurchase")
ap.add_argument("--protocols", default="full,full_nomask")
ap.add_argument("--metric", default="ndcg@10")
ap.add_argument("--n-boot", type=int, default=st.N_BOOT)
a = ap.parse_args()
out, seeds = Path(a.dir), st.parse_seeds(a.seeds)
strata, protos = a.strata.split(","), a.protocols.split(",")
pairs = [(lab, *names.split(":")) for lab, names in
         (item.split("=") for item in a.pairs.split(","))]
primary = [x for x in a.primary.split(",") if x]
assert all(p in [lab for lab, _, _ in pairs] for p in primary)

_cache: dict = {}


def rec(name: str) -> dict:
    if name not in _cache:
        base, _, own = name.partition("@")
        _cache[name] = st.load(out, base, st.parse_seeds(own) if own else seeds, a.split)
    return _cache[name]


def cmp(x: str, y: str, proto: str, stratum: str) -> dict:
    ra, rb = rec(x), rec(y)
    assert np.array_equal(ra["users"], rb["users"])
    if "@" not in x and "@" not in y:
        assert ra["seeds"] == rb["seeds"], (x, ra["seeds"], y, rb["seeds"])
    keep = st.STRATA[stratum](ra)
    r = st.gates(ra["x"][proto][a.metric][:, keep], rb["x"][proto][a.metric][:, keep],
                 n_boot=a.n_boot)
    r.update(protocol=proto, stratum=stratum)
    return r


def cell(name: str, proto: str, stratum: str) -> str:
    r = rec(name)
    v = r["x"][proto][a.metric][:, st.STRATA[stratum](r)].mean(1)
    return f"{v.mean():.4f} ± {v.std():.4f}" if len(v) > 1 else f"{v.mean():.4f}"


HEAD = ("| comparison (B − A) | n | A | B | Δ | relative | user CI95 | p(user) | Wilcoxon p "
        "| two-level CI95 | p(two-level) | seeds+ | uncorrected | Holm p (user / W / two-level) | after Holm |")
SEP = "|" + "---|" * (HEAD.count("|") - 1)


def row(lab: str, r: dict, mark_only: bool = False) -> str:
    h = r["holm"]
    g0, g1 = st.raw_grade(r), r["holm_grade"]
    if mark_only:      # descriptive rows: never "confirmed"
        g0 = "gates pass" + ("" if r["delta"] > 0 else " (−)") if g0.startswith("confirmed") else g0
        g1 = "gates pass" + ("" if r["delta"] > 0 else " (−)") if g1.startswith("confirmed") else g1
    return (f"| {lab} | {r['n_users']:,} | {r['a_mean']:.4f} | {r['b_mean']:.4f} "
            f"| {r['delta']:+.4f} | {r['delta'] / r['a_mean']:+.1%} | {st.ci(r['boot_ci'])} "
            f"| {st.fp(r['boot_p'])} | {st.wp(r)} | {st.ci(r['two_ci'])} "
            f"| {st.fp(r['two_p'])} | {r['seeds_pos']}/{r['n_seeds']} | {g0} "
            f"| {st.fp(h['boot_p'])} / {st.fp(h['w_p'])} / {st.fp(h['two_p'])} | {g1} |")


names = list(dict.fromkeys(n for _, x, y in pairs for n in (x, y)))
print(f"#### Absolute values ({a.split}, seed {a.seeds}, {a.metric}, mean ± seed standard deviation)\n")
print("| model | seeds | " + " | ".join(f"{st.LABEL[p]} {s}" for p in protos for s in strata)
      + " | best epoch (median / max) | epochs run (max) |")
print("|---|---|" + "---|" * (len(protos) * len(strata) + 2))
suf = "_val" if a.split == "val" else ""
for n in names:
    r = rec(n)
    base = n.partition("@")[0]
    runs = [json.loads(f.read_text()) for s in r["seeds"]
            if (f := out / f"{base}{suf}_seed{s}.json").exists()]
    hist = [x["history"] for x in runs if x.get("history")]
    ep = [max(h, key=lambda e: e["val_score"])["epoch"] for h in hist]
    ran = [h[-1]["epoch"] for h in hist]
    print(f"| `{n}` | {len(r['seeds'])} | "
          + " | ".join(cell(n, p, s) for p in protos for s in strata)
          + (f" | {int(np.median(ep))} / {max(ep)} | {max(ran)} |" if ep else " | — | — |"))

res = {lab: {(p, s): cmp(x, y, p, s) for p in protos for s in strata} for lab, x, y in pairs}
names_of = {lab: (x, y) for lab, x, y in pairs}
for proto in protos:                       # the registered family, on the overall row
    fam = [res[lab][proto, "overall"] for lab in primary]
    if fam:
        st.add_holm(fam, f"fam_{proto}")
if primary:
    print(f"\n#### Primary comparisons — overall, family = {{{', '.join(primary)}}} (Holm within the family)\n")
    print(HEAD.replace("| comparison (B − A) |", "| comparison (B − A) | protocol |"))
    print(SEP + "---|")
    for lab in primary:
        for proto in protos:
            r = dict(res[lab][proto, "overall"])
            r["holm"], r["holm_grade"] = r[f"fam_{proto}"], r[f"fam_{proto}_grade"]
            first = proto == protos[0]
            x, y = names_of[lab]
            print(row(f"**{lab}** `{x}` → `{y}`" if first else f"{lab}", r,
                      mark_only=not first).replace(" | ", f" | {st.LABEL[proto]} | ", 1))
    print(f"\n(The verdict is the {st.LABEL[protos[0]]} row. The rows of the other protocol give the values "
          "corrected for a family of the same size, for comparison)")
second = [lab for lab, _, _ in pairs if lab not in primary]
for proto in protos:                       # the stratum table: every pair x stratum
    rows = [res[lab][proto, s] for lab, _, _ in pairs for s in strata]
    st.add_holm(rows)
    print(f"\n#### By stratum — {st.LABEL[proto]} (Holm within the {len(rows)} rows of this table; "
          "not a verdict)\n")
    print(HEAD)
    print(SEP)
    for lab, x, y in pairs:
        for s in strata:
            print(row(f"{lab} · {s}", res[lab][proto, s], mark_only=True))
if second:
    print("\n(secondary comparisons: " + ", ".join(f"{lab} = `{names_of[lab][0]}` → `{names_of[lab][1]}`"
                                  for lab in second) + ")")
(out / "compare").mkdir(parents=True, exist_ok=True)
(out / "compare" / f"rev1_{a.tag}.json").write_text(json.dumps(
    {"pairs": {lab: {"a": x, "b": y} for lab, x, y in pairs}, "primary": primary,
     "seeds": seeds, "split": a.split, "metric": a.metric, "n_boot": a.n_boot,
     "rows": {lab: {f"{p}|{s}": r for (p, s), r in d.items()} for lab, d in res.items()}},
    indent=1))
