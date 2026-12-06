# Per-user records of the test runs

This folder holds, for every test run whose numbers are cited in the paper, the per-user
record of the run and its summary. All paired statistics, strata and tables of the paper
are computed from these files.

- The files are byte-for-byte copies of what the training and evaluation code wrote.
  `MANIFEST.tsv` lists every file with its size, SHA-256, dataset, split, result name,
  seed, kind (`per_user`, `summary`, `aggregate`) and bundle.
- **No row of any dataset is included.** A record holds a user index (the position of the
  user in our split of the dataset), stratum flags of that user, and the metrics the run
  obtained for that user. It contains no item, no transaction and no timestamp.
- Only test runs are included. Validation runs (hyperparameter tuning, the sensitivity
  analysis of the final-target weight) are not.

## Layout

The folders keep the names and relative paths the analysis scripts expect under
`results/`. Unpack (or copy) the content of `records/` to `results/` in a checkout of the
code and the scripts read it unchanged:

```bash
mkdir -p results && cp -R records/. results/
```

| Folder | Dataset and users | Runs |
|---|---|---|
| `beat/` | Katcher's, test users (3,358) | SASRec-T, SASRec-T+FW, TxnCausal-T, TxnCausal-T+FW, seeds 100–119; SASRec-T and TxnCausal-T+FW trained on 10% and 25% of the training users (`_frac0.1`, `_frac0.25`), seeds 100–109 |
| `bl_katchers/` | Katcher's, test users | GRU4Rec-T, GRU4Rec-T+FW, BERT4Rec-T, BERT4Rec-T+FW, seeds 100–119 (and copies of the four runs of `beat/`); `baselines.json`: the rules without training (aggregates only) |
| `abl_katchers/` | Katcher's, test users | the three position variants with and without FW, seeds 100–119 (and copies of the runs they are compared with) |
| `rev1_katchers/` | Katcher's, test users | NT-last, NT-mean, TxnPool with and without FW, seeds 100–119; TIFU-KNN-style (one deterministic run, `tifuknn_seed0`); copies of the runs they are compared with |
| `phase4/` | Katcher's, test users | BERT-NSP retrained: full catalog (`bert_nsp_sym_full`, seed 0) and the 1:49 protocol (`bert_nsp_sym`, seeds 0–2) |
| `bl_katchers_pub/` | Katcher's, test users | TxnCausal-T+FW evaluated on the published 1:49 negatives, seeds 100–119 (the partner of `bert_nsp_sym`) |
| `rev1_fold1/` … `rev1_fold4/` | Katcher's, new test users (folds 1–4; 13,429 users in total) | SASRec-T+FW and TxnCausal-T+FW, seeds 200–209 |
| `instacart_all/`, `bl_instacart_all/` | Instacart, all departments, test users (3,320) | SASRec-T+FW, TxnCausal-T+FW, GRU4Rec-T+FW (d = 1024), BERT4Rec-T, and the width-matched GRU4Rec-T (d = 512), seeds 100–119 |
| `rees46/`, `rees46_logged/` | REES46 electronics, test users (10,003; 11,153 with the repeated items kept) | SASRec-T+FW and TxnCausal-T+FW, seeds 100–119, for the two registered experiments (repeated items removed / kept) |

Some runs appear in more than one folder because each study compared its new runs with
copies of earlier ones; the copies are identical (same SHA-256 in the manifest).

## Files

`<folder>/per_user/<result name>_seed<k>.json.gz` — a JSON list with one object per test
user:

| Field | Meaning |
|---|---|
| `user_idx` | index of the user in the split (not an identifier of the source data) |
| `repeat` | the held-out target item occurs in the user's history |
| `has_copurchase` | the history contains a transaction with two or more items |
| `n_txn` | number of transactions in the history |
| `cold` | cold-start flag of the data pipeline (on Katcher's: at most three transactions in the history; not used in the paper) |
| `extra_strata` | dataset-specific stratum names of the user (Instacart, REES46), if any |
| `full` | metrics with the full catalog as candidates and the user's history items masked |
| `full_nomask` | the same without masking (absent in the BERT-NSP records) |
| `sampled` | metrics with the target ranked among 49 sampled negatives |

Each of the three metric objects has `mrr`, `recall@k` and `ndcg@k` for k = 1, 5, 10, 20.

`<folder>/<result name>_seed<k>.json` — the summary of the same run: the aggregates per
stratum under the three protocols (`full_catalog`, `full_nomask`, `sampled_1to49`), the
validation score of the selected epoch (`best_val`) and the training history.

## Result names and the models of the paper

A result name is `<model>[_final2]_<hyperparameters>`: `_final2` marks the final-target
weight (FW, λ = 2), and the suffix gives learning rate, width and dropout (`_mp`: mask
probability of BERT4Rec; `_frac`: fraction of the training users; `_fold<j>`: fold).

| Result name starts with | Model in the paper |
|---|---|
| `sasrec` | SASRec-T (`sasrec_final2`: SASRec-T+FW) |
| `txf_txn_causal` | TxnCausal-T (`txf_txn_causal_final2`: TxnCausal-T+FW) |
| `gru4rec`, `bert4rec` | GRU4Rec-T, BERT4Rec-T (`_final2`: +FW) |
| `sasrec_txnpos` | SASRec with transaction-level positions |
| `txf_txn_causal_itempos` | TxnCausal with item-level positions |
| `bert4rec_txnpos` | BERT4Rec with transaction-level positions |
| `sasrec_ntx` | NT-last |
| `sasrec_ntx_mean` | NT-mean |
| `txn_pool` | TxnPool-T (`txn_pool_final2`: TxnPool-T+FW) |
| `tifuknn` | TIFU-KNN-style |
| `bert_nsp_sym`, `bert_nsp_sym_full` | BERT-NSP, retrained |

## Recomputing the tables

With the records under `results/` (see above) and the environment of the code
(`uv sync`):

```bash
# Katcher's: both protocols, all strata, Holm-corrected paired comparisons, further
# metrics, the per-user distribution of the difference (parts A6 and A7 also read the dataset)
uv run python scripts/rev1_reanalysis.py --parts A1,A3,A4,A5
# the new test users (folds 1-4 pooled)
uv run python scripts/rev1_x5.py
# target / readout / mask decomposition, and the transaction-aware baselines
SF=sasrec_final2_lr0.00025_d128_do0.5; TC=txf_txn_causal_final2_lr0.00025_d128_do0.3
TI=txf_txn_causal_itempos_final2_lr0.00025_d128_do0.5
NL=sasrec_ntx_final2_lr0.000125_d128_do0.5; NM=sasrec_ntx_mean_final2_lr0.000125_d128_do0.5
TP=txn_pool_final2_lr0.000125_d128_do0.3; TPn=txn_pool_lr0.000125_d128_do0.3
TCn=txf_txn_causal_lr0.00025_d128_do0.3
uv run python scripts/rev1_compare.py --seeds 100-119 --tag x1 --primary C1,C2 \
  --pairs "C1=$SF:$NL,C2=$NM:$TI,C3=$NL:$NM,C13=$SF:$NM,P34=$TI:$TC,ALL=$SF:$TC"
uv run python scripts/rev1_compare.py --seeds 100-119 --tag x3 --primary K1,K2 \
  --pairs "K1=$TP:$TC,K2=tifuknn@0:$TC,K1s=$TP:$SF,K2s=tifuknn@0:$SF,K1n=$TPn:$TCn,FWp=$TPn:$TP"
# any pair of result names in one folder: the three gates per protocol and stratum
uv run mvcp-compare --dir results/bl_katchers --seeds 100-119 \
  --a bert4rec_lr0.001_d256_do0.5_mp0.4 --b $TC
# BERT-NSP against TxnCausal-T+FW (full catalog; 1:49 on the published negatives)
uv run python scripts/bl_bertnsp_paired.py --dir results/bl_katchers --seeds 100-119 \
  --bert-dir results/phase4 --models $TC
uv run python scripts/bl_bertnsp_paired.py --dir results/bl_katchers_pub --protocol sampled \
  --bert bert_nsp_sym --bert-seeds 0-2 --bert-dir results/phase4 --models $TC
# Instacart (the primary protocol there is the unmasked one) and REES46
uv run python scripts/report_ic.py --dir results/bl_instacart_all --seeds 100-119 --tag c1 \
  --strata overall,r1_in_last,r1_before,novel,repeat \
  --pairs "P1=gru4rec_final2_lr0.002_d1024_do0.5:txf_txn_causal_final2_lr0.002_d512_do0.1,P2=bert4rec_lr0.002_d256_do0.3_mp0.2:txf_txn_causal_final2_lr0.002_d512_do0.1"
uv run mvcp-compare --dir results/rees46 --seeds 100-119 \
  --a sasrec_final2_lr0.00025_d64_do0.7 --b txf_txn_causal_final2_lr0.00025_d64_do0.7
```

The bootstrap seeds are fixed, so the scripts print the same numbers on every run. The
scripts write their outputs under `results/<folder>/` (`reanalysis/`, `compare/`).
