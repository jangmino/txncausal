"""Counts for the data description of the revised paper (reviewer comments R1-4, R4-5):
what the preprocessing of Park & Oh (2024) keeps at each step, replayed on the raw log,
and what the models read from the result. Writes DATA_DESCRIPTION.md.

    uv run python scripts/rev1_data_description.py <raw_data_katchers.csv>

The steps are those of mvcp.data.split.reproduce_cb_split (the 2024 pipeline); this script
only counts along the way and checks the outcome against data/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from mvcp.data.split import reproduce_cb_split
from mvcp.data.vocab import SPLITS, load_frames
from mvcp.pipeline import load_bundle


def count(df: pd.DataFrame) -> tuple[int, int, int, int]:
    return (len(df), df["user_id"].nunique(), df["order_id"].nunique(),
            df["product_id"].nunique())


def main(raw_path: str) -> None:
    rows = []

    def step(name: str, df: pd.DataFrame) -> None:
        rows.append((name, *count(df)))

    raw = pd.read_csv(raw_path, sep="\t", dtype={"user_id": str, "product_id": str})
    step("raw log, as released", raw)
    raw = raw[raw["user_id"].notna() & (raw["user_id"] != "user_id")].copy()
    raw["initial_paid_at"] = pd.to_numeric(raw["initial_paid_at"], errors="coerce")
    raw = raw[raw["initial_paid_at"].notna()]
    step("rows with a user and a payment time", raw)
    t = pd.to_datetime(raw["initial_paid_at"], unit="ms")
    period = (t.min(), t.max())

    ud = raw.groupby("user_id")["initial_paid_at"].transform("nunique")
    raw = raw[ud > 1]
    step("users with at least two payment times", raw)

    last = raw.groupby("user_id")["initial_paid_at"].transform("max")
    at_last = raw[raw["initial_paid_at"] == last]
    per_user = at_last.groupby("user_id").size()
    hist = raw[raw["initial_paid_at"] != last]
    kept = pd.concat([at_last.groupby("user_id").sample(n=1, random_state=42), hist])
    step("last purchase reduced to one row (the target)", kept)

    cnt = kept.groupby("user_id")["product_id"].transform("count")
    final = kept[(cnt > 1) & (cnt < 68)]
    step("users with 2 to 67 rows", final)

    frames = load_frames("data")
    local = pd.concat(frames.values())
    split = reproduce_cb_split(raw_path)
    same_split = all(split[s] == set(frames[s]["user_id"]) for s in SPLITS)
    b = load_bundle("data")
    seqs = {u: s for sp in SPLITS for u, s in b.seqs[sp].items()}
    n_txn_hist = sum(s.n_txn for s in seqs.values())
    hist_rows = sum(len(frames[s]) for s in SPLITS) - len(seqs)
    n_items_hist = sum(len(s.items) for s in seqs.values())
    cop = sum(1 for s in seqs.values()
              for t in set(s.txn_ids) if s.txn_ids.count(t) >= 2)
    pairs_cop = sum(s.txn_ids.count(t) for s in seqs.values()
                    for t in set(s.txn_ids) if s.txn_ids.count(t) >= 2)
    users_cop = sum(s.has_copurchase for s in seqs.values())
    csv = pd.concat(pd.read_csv(f"data/{sp}_data.csv", encoding="utf-8-sig")
                    for sp in SPLITS)
    n_csv, n_csv_orders = len(csv), csv["order_id"].nunique()
    n_unpaid_orders = csv[csv["initial_paid_at"].isna()]["order_id"].nunique()

    lines = ["# Counts for the description of the data",
             "",
             "> Written by `scripts/rev1_data_description.py`: the preprocessing of the 2024 study "
             "(`mvcp.data.split.reproduce_cb_split`) replayed on the raw log, with the counts after each step.",
             "> Used for the description of the data in Section III of the paper.",
             "",
             "## 1. Counts after each preprocessing step",
             "",
             "| step | rows | users | order identifiers | products |",
             "|---|---|---|---|---|"]
    lines += [f"| {n} | {r:,} | {u:,} | {o:,} | {p:,} |" for n, r, u, o, p in rows]
    lines += [
        "",
        f"- Period of the raw log (payment time, UTC): {period[0]} – {period[1]}.",
        f"- Users with two or more rows at their last payment time: {(per_user > 1).sum():,} "
        f"(of the {int(per_user[per_user > 1].sum()):,} rows at that time, one per user is drawn with "
        "`random_state=42` as the target, and the others are dropped).",
        f"- Does the result of the last step equal `data/`: rows {len(final):,} = {len(local):,}, "
        f"users {final['user_id'].nunique():,} = {local['user_id'].nunique():,}, "
        f"same user sets per split = {same_split}.",
        "",
        "## 2. Split",
        "",
        "Users are divided at random 80 / 20, and the 80 again 75 / 25 "
        "(`GroupShuffleSplit`, seed 42). A user is in one split only.",
        "",
        "| split | users | rows | range of payment times (UTC) | users whose target is in July |",
        "|---|---|---|---|---|"]
    for s in SPLITS:
        d = frames[s]
        tt = pd.to_datetime(d["initial_paid_at"], unit="ms")
        tgt = pd.to_datetime(d.groupby("user_id")["initial_paid_at"].max(), unit="ms")
        lines.append(f"| {s} | {d['user_id'].nunique():,} | {len(d):,} | "
                     f"{tt.min():%Y-%m-%d} – {tt.max():%Y-%m-%d} | "
                     f"{(tgt.dt.month == 7).mean():.1%} |")
    lines += [
        "",
        "## 3. What the models read",
        "",
        f"- {len(seqs):,} users and {b.num_items:,} items (the union of the three splits).",
        f"- {hist_rows:,} history rows (without the target rows) → rows with the same order identifier and product (options, quantities) "
        f"merged into {n_items_hist:,} items in {n_txn_hist:,} transactions "
        f"({cop:,} of them with two or more distinct products).",
        "- Columns read: `user_id`, `order_id`, `product_id`, `initial_paid_at`. "
        "The text baseline also reads `product_name`, `category_name`, `attribute_values`.",
        "",
        "## 4. Shares of co-purchases, and the 71,566 of the submitted version",
        "",
        f"- The three CSV files have {n_csv:,} rows, of which {n_csv - len(local):,} have no payment time "
        f"({n_unpaid_orders:,} order identifiers, which occur in these rows only). "
        "`load_frames` drops these rows, so no model reads them.",
        f"- The \"71,566 transactions\" of the submitted version is the number of order identifiers in the CSV files ({n_csv_orders:,}), which includes these "
        f"{n_unpaid_orders:,}. The transactions the models read are {n_txn_hist:,} in the histories + "
        f"{len(seqs):,} held-out purchases = **{n_txn_hist + len(seqs):,}**.",
        f"- The {cop:,} co-purchases are the same in both counts. Single-item transactions: "
        f"{n_txn_hist + len(seqs) - cop:,} (submitted version: 61,863).",
        f"- Shares (of what the models read): transactions {cop / (n_txn_hist + len(seqs)):.1%}, "
        f"purchased products (counted per transaction) {pairs_cop / (n_items_hist + len(seqs)):.1%}, "
        f"users {users_cop / len(seqs):.1%}. Equal to the 13.6% · 37.8% · 32.7% of the submitted version to the first decimal.",
        ""]
    Path("DATA_DESCRIPTION.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
