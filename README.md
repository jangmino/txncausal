# TxnCausal

Code, data, and per-user results for the paper

> Jiyeon Kim and Jangmin Oh, "A Transaction-Causal Transformer for Next-Item
> Recommendation in E-Commerce with Co-Purchases," submitted to *IEEE Access*, 2026.

The paper studies next-item recommendation on purchase histories in which several items
are bought in one transaction. It takes the transaction as the unit at which a model
predicts (every transaction boundary predicts the items of the next transaction) and
reads (the user state is computed from a whole transaction), and it has two
implementations of this principle. TxnCausal is a transformer over items: the items of a
transaction share one position and attention is block-causal across transactions, so
that the scores do not depend on the order within a transaction. TxnPool pools each
transaction into one token and runs a causal transformer over the tokens.

The repository contains both models, the variants that separate the training targets, the
readout, the attention mask, and the positions, three sequential baselines (SASRec,
GRU4Rec, BERT4Rec), a frequency baseline without training adapted from TIFU-KNN, the
text-based baseline ConcurrentBERT-NSP, the evaluation harness with its three
significance gates and the Holm correction, the Katcher's dataset, one queue file for
every run behind a number in the paper, and the per-user records of the test runs, from
which the tables can be recomputed without a GPU.

Section and table numbers below are those of the revised manuscript. Numbers with an S
are in its supplementary material.

## Contents

```
src/mvcp/
  models/        txn_causal.py (TxnCausal; NT-last and NT-mean are options of its encoder),
                 txn_hier.py (TxnPool), sasrec.py, gru4rec.py, bert4rec.py,
                 transformer.py (shared encoder), registry.py (model names)
  data/          vocab.py, dataset.py, split.py, negatives.py   Katcher's
                 folds.py                                       the folds of the new test users
                 instacart_all.py, rees46.py                    builders for the public datasets
                 instacart.py                                   loader of the built packages
  train/loop.py  one training loop for every model
  eval/          harness.py (ranking protocols), strata.py
  compare.py     paired comparison with the three gates (mvcp-compare)
  baselines/     tifuknn.py (TIFU-KNN-style), concurrentbert.py (ConcurrentBERT-NSP)
  cli.py         mvcp-prep, mvcp-stats, mvcp-train
configs/
  train/default.yaml      default hyperparameters
  data/*.yaml             per-dataset settings
  queue/*.txt             every run: <model> <seed> [options], one per line
scripts/
  run_queue.sh            runs a queue file with N concurrent jobs
  report_*.py             tables from the result files
  rev1_*.py               the analyses added in the revision: gates with p-values and
                          Holm correction (rev1_stats.py, rev1_compare.py), new test users
                          (rev1_x5.py), re-analyses of the earlier runs (rev1_reanalysis.py)
  *_expand_queue.py       the expansion rounds of the tuning procedure
  instacart_baselines.py  the ranking rules without training
tests/                    unit tests, among them those named in Section S3 of the paper
data/                     the Katcher's dataset; see "Data" for Instacart and REES46
records/                  per-user records and summaries of the test runs (records/README.md)
tables/seed_results.csv   per-seed scores of the main models, all protocols and strata
```

## Setup

Python 3.10 or later and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev        # creates .venv from uv.lock (PyTorch 2.8.0)
uv run pytest -q           # 233 passed, 13 skipped
uv run mvcp-prep           # checks the split and the released negatives -> PREFLIGHT.md
```

The skipped tests need the two public datasets (11 tests; they run once the packages of
"Data" are built) or a GPU (2 tests). On Linux, `uv sync` installs the CUDA 12.8 build of
PyTorch; all runs of the paper were made with it on one NVIDIA RTX 4090. On macOS the CPU
build is installed, which is enough for the tests, for the quick check below, and for
recomputing the tables from the released records.

A quick check on a CPU (about two minutes on a laptop):

```bash
uv run mvcp-train --model txf_txn_causal_final2 --seed 0 --dim 128 --dropout 0.3 \
    --lr 0.00025 --eval-split val --epochs 3 --device cpu --out results/quick
```

It trains TxnCausal with final-target weighting for three epochs and prints the
validation score, about 0.19 in full-catalog NDCG@10 (the tuned model reaches 0.207 after
early stopping).

## Data

### Katcher's (included)

`data/train_data.csv`, `data/val_data.csv`, and `data/test_data.csv` are the purchase log
of Katcher's, a Korean e-commerce platform, from April to July 2023: 16,787 users and
1,608 items, split by user into 10,071 / 3,358 / 3,358. The files are the split of
Park and Oh (2024), whose raw log is public in the repository of that study
([msparkDev/ConcurrentBERT-Recommender](https://github.com/msparkDev/ConcurrentBERT-Recommender));
`data/negatives/published.json` holds the 49 negatives per test user released with it.
`data/README.md` describes the columns and the terms of use.

An item is a `product_id`, and a transaction is the set of distinct products that share an
`order_id`. For each user, one item bought at the last purchase time is the held-out
target, and everything before that time is the input history.

The experiment on new test users (Section VI-C) uses the same files. The 13,429 training
and validation users are divided at random into four folds; `--fold j` makes fold j the
test users and the next fold the validation users, and trains on all other users, the
original test users included (`src/mvcp/data/folds.py`; the folds are pinned by a
checksum in `tests/test_folds.py`).

### Instacart (download)

The Instacart data are not redistributed here. The six CSV files are public; the copy we
used is a Kaggle mirror that downloads without an account.

```bash
mkdir -p data/instacart_raw
curl -L -o data/instacart_raw/instacart.zip \
  https://www.kaggle.com/api/v1/datasets/download/yasserh/instacart-online-grocery-basket-analysis-dataset
unzip data/instacart_raw/instacart.zip -d data/instacart_raw
uv run python -m mvcp.data.instacart_all      # -> data/instacart_all/ (about 40 seconds)
```

| File | sha256, first 16 hex digits |
|---|---|
| `orders.csv` | `92a60ced67ac33bd` |
| `order_products__prior.csv` | `27b59dc9cf0d485f` |
| `order_products__train.csv` | `d27c4034883051c8` |
| `products.csv` | `abc61fdd748003d2` |
| `aisles.csv` / `departments.csv` | `2c5f4677761907d3` / `e6829cea3da95ec2` |

The builder draws the sample of the paper (16,596 users, all 21 departments, 23,653
items; 9,958 / 3,318 / 3,320) and writes `manifest.json` with the checksums
`sha_split = 39f61508b03318be` and `sha_target = fa7e5d62acc3287f`. `data/instacart/split.json`
lists the users of an earlier two-department sample, which the builder excludes. The
builder also writes `data/instacart_pdnew/`, a two-department subset of the same users
that the paper does not use.

### REES46 (download)

Used for one paragraph of Section VIII-A. Public on Kaggle
(`mkechinov/ecommerce-purchase-history-from-electronics-store`, data provided by the
REES46 Marketing Platform).

```bash
mkdir -p data/rees46_raw
curl -L -o data/rees46_raw/kz.zip \
  https://www.kaggle.com/api/v1/datasets/download/mkechinov/ecommerce-purchase-history-from-electronics-store
unzip data/rees46_raw/kz.zip -d data/rees46_raw
uv run python -m mvcp.data.rees46             # -> data/rees46/
```

`kz.zip` has the checksum `88dbf392f4663d1a` and `kz.csv` `5ac5727e68300848`. The manifest
of `data/rees46/` gives `sha_split = f7c3e7e7ff40cbf9` and `sha_target = 9180393e7b58d8e0`
(50,170 users, 7,563 items). The builder also writes `data/rees46_logged/`, the same
users with the repeated items kept.

## Model names

The queue files and the result files use the names of the registry
(`src/mvcp/models/registry.py`). A result name is the model name followed by its options,
for example `txf_txn_causal_final2_lr0.00025_d128_do0.3`.

| Paper | Registry name | Katcher's (lr, d, dropout) | Instacart |
|---|---|---|---|
| SASRec-T | `sasrec` | 2.5e-4, 128, 0.5 | 1e-3, 512, 0.3 |
| SASRec-T+FW | `sasrec_final2` | same | same |
| TxnCausal-T | `txf_txn_causal` | 2.5e-4, 128, 0.3 | 2e-3, 512, 0.1 |
| TxnCausal-T+FW | `txf_txn_causal_final2` | same | same |
| TxnPool-T+FW | `txn_pool_final2` | 1.25e-4, 128, 0.3 | |
| GRU4Rec-T+FW | `gru4rec_final2` | 5e-4, 256, 0.3 | 2e-3, 1024, 0.5 |
| BERT4Rec-T | `bert4rec` | 1e-3, 256, 0.5, masking 0.4 | 2e-3, 256, 0.3, masking 0.2 |
| NT-last (with FW) | `sasrec_ntx_final2` | 1.25e-4, 128, 0.5 | |
| NT-mean (with FW) | `sasrec_ntx_mean_final2` | 1.25e-4, 128, 0.5 | |
| SASRec variant | `sasrec_txnpos_final2` | 2.5e-4, 128, 0.3 | |
| TxnCausal variant | `txf_txn_causal_itempos_final2` | 2.5e-4, 128, 0.5 | |
| BERT4Rec variant | `bert4rec_txnpos` | 5e-4, 128, 0.3, masking 0.4 | |
| TIFU-KNN-style | `tifuknn` (`mvcp.baselines.tifuknn`, not in the registry) | k 700, m 2, r_b 0.5, r_g 0.3, α 0.9 | |

A name without `_final2` is the same model without final-target weighting (FW, λ = 2);
`_final1.5`, `_final3`, and `_final4` are the other weights of Table S3. The remaining
entries of the registry are the variants of the screening on validation data (Section S2).

## Result folders

A run writes `OUT/<name>_seed<seed>.json` (scores by protocol and stratum, training
history) and `OUT/per_user/<name>_seed<seed>.json.gz` (the metrics and the stratum flags
of every user). All paired statistics are computed from the per-user records.

Two layouts of `results/` occur below, and they hold the same files.

- `records/` keeps the folders of the development repository, in which every study wrote
  to a folder of its own (`beat`, `bl_katchers`, `abl_katchers`, `rev1_katchers`,
  `rev1_fold1` to `rev1_fold4`, `phase4`, ...; the table in `records/README.md`). The
  analysis scripts added in the revision (`scripts/rev1_*.py`) read these names.
- The commands of "Reproducing the runs" write the earlier runs to one folder per dataset
  (`results/katchers`, `results/katchers_pub`, `results/bert_nsp`,
  `results/instacart_all`, `results/rees46`) and the runs of the revision to
  `results/rev1_katchers` and `results/rev1_fold1` to `results/rev1_fold4`. To run the
  `rev1_*.py` scripts on runs regenerated this way, link the names of the first layout:

```bash
cd results
for d in beat bl_katchers abl_katchers; do ln -s katchers $d; done
ln -s katchers_pub bl_katchers_pub; ln -s bert_nsp phase4; ln -s instacart_all bl_instacart_all
cd ..
```

## Recomputing the tables from the released records

`records/` holds the per-user record and the summary of every test run cited in the paper
(1,085 runs; no row of any dataset). With the records under `results/`, the commands below
recompute the paired comparisons and the tables. They need no GPU and take a few minutes.

```bash
mkdir -p results && cp -R records/. results/

# Katcher's, the runs of the submitted version: scores under both rankings with seed
# standard deviations (Table 7; also writes tables/seed_results.csv), Holm correction of
# the registered comparisons and of Tables 8, 9, and 16, the secondary metrics (Table 14),
# the per-user differences (Table S6), and the split by the structure of the history
# (Table 10) -> results/rev1_katchers/reanalysis/A*.md
uv run python scripts/rev1_reanalysis.py --parts A1,A3,A4,A5,A6

# new test users, folds 1-4 pooled (Table 11)
uv run python scripts/rev1_x5.py

SF=sasrec_final2_lr0.00025_d128_do0.5; TC=txf_txn_causal_final2_lr0.00025_d128_do0.3
TI=txf_txn_causal_itempos_final2_lr0.00025_d128_do0.5
NL=sasrec_ntx_final2_lr0.000125_d128_do0.5; NM=sasrec_ntx_mean_final2_lr0.000125_d128_do0.5
TP=txn_pool_final2_lr0.000125_d128_do0.3; TPn=txn_pool_lr0.000125_d128_do0.3
TCn=txf_txn_causal_lr0.00025_d128_do0.3
# single-step decomposition: targets, readout, mask, positions (Table 13)
uv run python scripts/rev1_compare.py --seeds 100-119 --tag x1 --primary C1,C2 \
  --pairs "C1=$SF:$NL,C2=$NM:$TI,C3=$NL:$NM,C13=$SF:$NM,P34=$TI:$TC,ALL=$SF:$TC"
# TxnPool and the TIFU-KNN-style baseline (Table 8, block K; Table S4)
uv run python scripts/rev1_compare.py --seeds 100-119 --tag x3 --primary K1,K2 \
  --pairs "K1=$TP:$TC,K2=tifuknn@0:$TC,K1s=$TP:$SF,K2s=tifuknn@0:$SF,K1n=$TPn:$TCn,FWp=$TPn:$TP"
uv run python scripts/rev1_compare.py --seeds 100-119 --tag x3_cells \
  --strata cop_novel,cop_repeat,single_novel,single_repeat \
  --pairs "K1=$TP:$TC,K2=tifuknn@0:$TC,K1s=$TP:$SF,K2s=tifuknn@0:$SF"
```

`rev1_compare.py` prints the absolute scores, the registered primary comparisons as one
Holm family, and a table by stratum for each ranking. Every row is B − A for a pair
`LABEL=A:B`; `tifuknn@0` reads the single run of the deterministic baseline. The
bootstrap seeds are fixed, so the scripts print the same numbers on every run.
`records/README.md` describes the files and gives the commands for the earlier tools
(`mvcp-compare`, `report_ic.py`, `bl_bertnsp_paired.py`) on the same folders.

Three analyses need more than the records:

- `rev1_reanalysis.py --parts A6` reads the Katcher's histories (included). `--parts A7`,
  the count of users whose history exceeds the input window, also reads the Instacart
  package of "Data".
- The records of REES46 hold the two models with FW. The comparisons with the two
  unweighted models (`rz_c1.txt`) need those runs.
- `scripts/rev1_a8.py` compares the Wilcoxon p-values of `mvcp-compare` and of
  `rev1_stats.py`, which average over seeds in a different order (two p-values of Table 8
  differ in the last printed digit from the submitted version for this reason). Its last
  table re-reads two files that `report_ic.py` writes; create them first:

```bash
G=gru4rec_final2_lr0.0005_d256_do0.3; B=bert4rec_lr0.001_d256_do0.5_mp0.4
SO=sasrec_txnpos_final2_lr0.00025_d128_do0.3
uv run python scripts/report_ic.py --dir results/bl_katchers --seeds 100-119 --tag c1 \
    --primary full --strata overall,novel,repeat,copurchase --pairs "P1=$G:$TC,P2=$B:$TC"
uv run python scripts/report_ic.py --dir results/abl_katchers --seeds 100-119 --tag c1 \
    --primary full --strata overall,novel,repeat,copurchase --pairs "P1=$SF:$SO"
uv run python scripts/rev1_a8.py
```

## Reproducing the runs

Every run is a line of a queue file. `scripts/run_queue.sh -P N -o OUT QUEUE` runs the
file with N concurrent jobs and skips finished jobs, so the same command resumes.

The command blocks below share shell variables (`R`, `T`, `S`, `G`, `B`, ...); run them in
one shell, in order.

Runs are seeded and regenerate bit for bit on the same hardware and software. Times are
for one RTX 4090.

### Katcher's: TxnCausal and SASRec (Tables 7, 8 S1-S5, and 12)

```bash
R=results/katchers
scripts/run_queue.sh -P 12 -o $R configs/queue/beat_c2.txt     # 60 test runs, about 27 minutes
scripts/run_queue.sh -P 12 -o $R configs/queue/beat_post.txt   # symmetric control, training-set size
T=txf_txn_causal_final2_lr0.00025_d128_do0.3
uv run mvcp-compare --dir $R --seeds 100-119 --a sasrec_final2_lr0.00025_d128_do0.5 --b $T   # S1: +0.0050
uv run mvcp-compare --dir $R --seeds 100-119 --a sasrec_lr0.00025_d128_do0.5 --b $T          # +0.0095
uv run mvcp-compare --dir $R --seeds 100-119 --a sasrec_lr0.00025_d128_do0.5 \
    --b txf_txn_causal_lr0.00025_d128_do0.3                                                  # +0.0046
uv run mvcp-compare --dir $R --seeds 100-109 --a sasrec_lr0.00025_d128_do0.5_frac0.1 \
    --b ${T}_frac0.1                                              # 10% of the training users (Section VIII-A)
```

`mvcp-compare` prints, for the masked (`full`) and the unmasked (`full_nomask`) ranking
and for the strata overall, novel, repeat, and copurchase, the two means, the difference
B - A, the user-level bootstrap interval, the Wilcoxon p-value, the seed-by-user two-level
interval, and the number of seeds with a positive difference, followed by the verdict of
the three gates on the overall score. It uses 2,000 bootstrap resamples and applies no
correction for multiple comparisons; the tables of the paper use 10,000 resamples and the
Holm correction of `scripts/rev1_stats.py` (see "Recomputing the tables"), so the ends of
some intervals differ in the fourth decimal.

### Katcher's: GRU4Rec and BERT4Rec (Tables 7, 8 G and B, and 9)

```bash
scripts/run_queue.sh -P 12 -o $R configs/queue/bl_k_c1.txt     # 80 test runs, about 65 minutes
G=gru4rec_final2_lr0.0005_d256_do0.3; B=bert4rec_lr0.001_d256_do0.5_mp0.4
S=sasrec_final2_lr0.00025_d128_do0.5
uv run python scripts/report_ic.py --dir $R --seeds 100-119 --tag baselines --primary full \
    --strata overall,novel,repeat,copurchase --detail --pairs "G=$G:$T,B=$B:$T,SG=$G:$S,SB=$B:$S"
uv run python scripts/report_abl_cells.py --dir $R --seeds 100-119 \
    --pairs "GRU4Rec=$G:$T,BERT4Rec=$B:$T,SASRec=$S:$T"         # the four cells of Table 9
uv run python scripts/instacart_baselines.py --data katchers --primary full_catalog \
    --strata copurchase --out $R/baselines.json                 # the rules without training
```

### Katcher's: position variants (Tables 8 P1-P3 and S5)

```bash
scripts/run_queue.sh -P 12 -o $R configs/queue/abl_k_c1.txt    # 120 test runs, about 59 minutes
SO=sasrec_txnpos_final2_lr0.00025_d128_do0.3; TI=txf_txn_causal_itempos_final2_lr0.00025_d128_do0.5
BO=bert4rec_txnpos_lr0.0005_d128_do0.3_mp0.4
uv run python scripts/report_ic.py --dir $R --seeds 100-119 --tag decomp --primary full \
    --strata overall,novel,repeat,copurchase --detail \
    --pairs "P1=$S:$SO,P2=$SO:$T,P3=$BO:$T,pos_block=$TI:$T,mask_item=$S:$TI,bert=$B:$BO"
uv run python scripts/report_abl_interaction.py --dir $R --seeds 100-119 --ii $S --io $SO --bi $TI --bo $T
uv run python scripts/report_abl_cells.py --dir $R --seeds 100-119 --pairs "P2=$SO:$T,P3=$BO:$T"
```

### Katcher's: target variants, TxnPool, and the TIFU-KNN-style baseline (Tables 7, 8 K, 13, and S4)

```bash
RK=results/rev1_katchers
scripts/run_queue.sh -P 12 -o $RK configs/queue/rev1_x1_c.txt   # NT-last, NT-mean: 80 test runs
scripts/run_queue.sh -P 12 -o $RK configs/queue/rev1_x3_c.txt   # TxnPool: 40 test runs
uv run python -m mvcp.baselines.tifuknn eval --split test --k 700 --m 2 --rb 0.5 --rg 0.3 \
    --alpha 0.9 --out $RK                                       # deterministic, on a CPU
# rev1_compare.py reads both models of a pair from one folder: copy the earlier runs
for n in sasrec sasrec_final2; do cp $R/${n}_lr0.00025_d128_do0.5_seed1??.json $RK/
  cp $R/per_user/${n}_lr0.00025_d128_do0.5_seed1??.json.gz $RK/per_user/; done
for n in txf_txn_causal txf_txn_causal_final2; do cp $R/${n}_lr0.00025_d128_do0.3_seed1??.json $RK/
  cp $R/per_user/${n}_lr0.00025_d128_do0.3_seed1??.json.gz $RK/per_user/; done
for n in txf_txn_causal_itempos txf_txn_causal_itempos_final2; do
  cp $R/${n}_lr0.00025_d128_do0.5_seed1??.json $RK/
  cp $R/per_user/${n}_lr0.00025_d128_do0.5_seed1??.json.gz $RK/per_user/; done
```

The comparisons are the `rev1_compare.py` commands of "Recomputing the tables". The
grid of the TIFU-KNN-style baseline on validation data is
`uv run python -m mvcp.baselines.tifuknn tune --out $RK` (11,550 settings, about 18
minutes on a CPU).

### Katcher's: new test users (Table 11)

```bash
for j in 1 2 3 4; do
  scripts/run_queue.sh -P 12 -o results/rev1_fold$j configs/queue/rev1_x5_fold$j.txt   # 20 runs each
done
uv run python scripts/rev1_x5.py     # reads results/rev1_fold1..4, and results/beat for the original test users
```

### Katcher's: weight of final-target weighting (Table S3) and cost (Table 15)

```bash
scripts/run_queue.sh -P 12 -o $RK configs/queue/rev1_x2.txt    # λ in {1.5, 3, 4}: 60 validation runs
uv run python scripts/rev1_x2.py
uv run python scripts/rev1_cost.py                             # with the GPU otherwise idle
```

`rev1_x2.py` also reads the validation runs with λ = 1 and λ = 2 (seeds 0-9 of `sasrec`,
`sasrec_final2`, `txf_txn_causal`, and `txf_txn_causal_final2` at their selected
configurations) from `$RK`. They are lines of `beat_0d_ext.txt`, `beat_r1.txt`,
`beat_r1_sasfill.txt`, and `beat_post.txt`; copy them from `$R` as above (their names end
in `_val_seed<k>`). `rev1_cost.py` measures the time per epoch and per scored user and
reads the number of epochs from the test runs in the folders of the first layout of
"Result folders".

The three registered experiments of the revision, the tuning of their models, and the
runs of Table S3 are 540 training runs (566 queue lines, some of which repeat a run of an
earlier queue) and took about 4.3 hours with overlapping queues.

### Katcher's: ConcurrentBERT-NSP (Tables 7, 8 N1-N7, and S1)

Needs the extra dependencies and a GPU. These runs were made before seeding was fixed in
the training code and regenerate statistically, not bit for bit.

```bash
uv pip install -e ".[bert]"
C="uv run python -m mvcp.baselines.concurrentbert"
# the released code as is (0.6496 under the sampled 1:49 protocol)
$C prep  --workdir artifacts/bert_nsp
$C train --workdir artifacts/bert_nsp
$C eval  --workdir artifacts/bert_nsp --tag bert_nsp
$C eval  --workdir artifacts/bert_nsp --tag bert_nsp_swap --swap-target-rep   # target text from the source of the negatives
# the retrained version (0.5574 +- 0.0037 over three runs; full catalog 0.1589)
$C prep  --workdir artifacts/bert_nsp_sym --text repaired --cand canonical
for s in 0 1 2; do
  $C train --workdir artifacts/bert_nsp_sym --seed $s            # about 40 minutes each
  $C eval  --workdir artifacts/bert_nsp_sym --seed $s --tag bert_nsp_sym
done
$C eval  --workdir artifacts/bert_nsp_sym --seed 0 --tag bert_nsp_sym --full   # about 2.4 hours
# paired with the ID-based models
uv run python scripts/bl_bertnsp_paired.py --dir $R --models $T,$S,$G,$B
scripts/run_queue.sh -P 12 -o results/katchers_pub configs/queue/bl_k_pubdraw.txt
uv run python scripts/bl_bertnsp_paired.py --dir results/katchers_pub --protocol sampled \
    --bert bert_nsp_sym --bert-seeds 0-2 --models $T
```

### Instacart (Table 16)

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
I=results/instacart_all
scripts/run_queue.sh -P 2 -o $I configs/queue/ia_c1.txt        # 40 test runs, about 5 hours
scripts/run_queue.sh -P 3 -o $I configs/queue/bl_ia_c1.txt     # GRU4Rec, BERT4Rec
scripts/run_queue.sh -P 3 -o $I configs/queue/bl_ia_c2.txt     # GRU4Rec with its width capped (footnote)
TA=txf_txn_causal_final2_lr0.002_d512_do0.1
uv run python scripts/report_ic.py --dir $I --seeds 100-119 --tag table16 --detail \
    --strata overall,r1_in_last,r1_before,novel,repeat \
    --pairs "S=sasrec_final2_lr0.001_d512_do0.3:$TA,G=gru4rec_final2_lr0.002_d1024_do0.5:$TA,B=bert4rec_lr0.002_d256_do0.3_mp0.2:$TA,Gcap=gru4rec_lr0.008_d512_do0.3:$TA"
uv run python scripts/instacart_baselines.py --data instacart_all --strata r1_in_last,r1_before
```

The primary metric on Instacart is the unmasked ranking, the default of `report_ic.py`.
The strata `r1_in_last`, `r1_before`, and `novel` are the columns "previous", "earlier",
and "first-time" of Table 16.

### REES46 (Section VIII-A)

```bash
scripts/run_queue.sh -P 12 -o results/rees46 configs/queue/rz_c1.txt
uv run python scripts/report_ic.py --dir results/rees46 --seeds 100-119 --tag c1 --primary full \
    --pairs "P1=sasrec_final2_lr0.00025_d64_do0.7:txf_txn_causal_final2_lr0.00025_d64_do0.7"
```

### Data description (Table 2)

`scripts/rev1_data_description.py <raw log>` replays the preprocessing of Park and Oh
(2024) on the raw log of their repository and prints the number of rows, users, orders,
and products after each step, with a check that the outcome equals the files in `data/`.

### Tuning (Section S2, Table S2)

Tuning used the validation split only (`--eval-split val`). The queue files below hold the
runs in the order in which they were made; the expansion rounds were generated by the
`*_expand_queue.py` scripts from the results of the round before.

| Models | Queue files (`configs/queue/`) | Table |
|---|---|---|
| Katcher's: SASRec, TxnCausal | `beat_0d`, `beat_0d_ext`, `beat_r1`, `beat_r1_sasfill` | `scripts/report_beat_grid.py --dir $R` |
| Katcher's: screening of variants | `beat_r1`, `beat_r2`, `beat_r2a`, `beat_r2b`, `beat_r3`, `beat_r4` | `scripts/screen_round.py` |
| Katcher's: GRU4Rec, BERT4Rec | `bl_k_0c`, `bl_k_mp`, `bl_k_grid`, `bl_k_r1`-`bl_k_r3`, `bl_k_mp2`, `bl_k_val10_gru`, `bl_k_val10_bert` | `scripts/report_ic_grid.py --dir $R --models gru4rec,bert4rec --protocol full_catalog` |
| Katcher's: position variants | `abl_k_0c`, `abl_k_mp`, `abl_k_grid_2x2`, `abl_k_grid_bert`, `abl_k_r1_2x2`, `abl_k_r1_bert`, `abl_k_probe_2x2`, `abl_k_mp2`, `abl_k_val10_2x2`, `abl_k_val10_bert` | `scripts/report_ic_grid.py --dir $R --models sasrec_txnpos_final2,txf_txn_causal_itempos_final2,bert4rec_txnpos --protocol full_catalog` |
| Katcher's: NT-last, NT-mean | `rev1_0c`, `rev1_x1_grid`, `rev1_x1_r1`, `rev1_x1_val10` | `scripts/report_ic_grid.py --dir $RK --models sasrec_ntx_final2,sasrec_ntx_mean_final2 --protocol full_catalog` |
| Katcher's: TxnPool | `rev1_0c`, `rev1_x3_grid`, `rev1_x3_r1`, `rev1_x3_probe`, `rev1_x3_val10` | `scripts/report_ic_grid.py --dir $RK --models txn_pool --protocol full_catalog` |
| Instacart: SASRec, TxnCausal | `ia_0c`, `ia_p1_grid`, `ia_p1_r1`, `ia_p1_val10`; after the test runs `ia_p1_r2`, `ia_p1_r2_val10` | `scripts/report_ic_grid.py --dir $I --seeds 0-2` |
| Instacart: GRU4Rec, BERT4Rec | `bl_ia_0c`, `bl_ia_mp`, `bl_ia_grid_gru`, `bl_ia_grid_bert`, `bl_ia_r1_gru`-`bl_ia_r3_gru`, `bl_ia_r1_bert`, `bl_ia_mp2`, `bl_ia_probe_gru`, `bl_ia_val10_gru`, `bl_ia_val10_bert`; width-capped GRU4Rec `bl_ia_cap_r1_gru`, `bl_ia_cap_r2_gru`, `bl_ia_cap_val10_gru` | `scripts/report_ic_grid.py --dir $I --models gru4rec,bert4rec --seeds 0-2` |
| REES46: SASRec, TxnCausal | `rz_0c`, `rz_p1_grid`, `rz_p1_r1`-`rz_p1_r4`, `rz_p1_probe_do0.8`, `rz_p1_val10` | `scripts/report_ic_grid.py --dir results/rees46 --protocol full_catalog` |

The first line of each queue file says what it is. `beat_0c.txt` is the first
confirmatory experiment (TxnCausal and SASRec at default hyperparameters, +0.0018).
`rev1_0c_fold.txt` holds two validation runs on the re-drawn split, made before the
registered runs on new test users.

## Pre-registered experiments

The models, seeds, primary comparisons, gates, and decision rules of each experiment
below were committed to the research log of the development repository before its test
runs started. The hash is that commit. The seeds are 100-119, and 200-209 for the new
test users.

| Experiment | Commit | Result (registered metric, overall) |
|---|---|---|
| Katcher's: TxnCausal vs SASRec at default hyperparameters | `b13a390` | +0.0018, not significant |
| Katcher's: TxnCausal-T+FW vs SASRec-T | `963f6b7` | +0.0095, all three gates |
| Katcher's: symmetric control, TxnCausal-T+FW vs SASRec-T+FW; training-set size | `2d60ed6` | +0.0050, confirmed (S1) |
| Katcher's: GRU4Rec-T+FW, BERT4Rec-T | `6110121` | +0.0137, +0.0140, confirmed (G1, B1) |
| Katcher's: position variants P1, P2, P3 | `90203c3` | +0.0002 n.s., +0.0047 trend, +0.0184 confirmed |
| Instacart: SASRec-T+FW | `8aaa358` | +0.0169, confirmed |
| Instacart: GRU4Rec-T+FW, BERT4Rec-T | `76d2489` | +0.0107 trend, +0.0141 confirmed |
| Instacart: width-capped GRU4Rec | `8b9f5af` | +0.0066, trend |
| REES46: SASRec-T+FW | `331efa1` | -0.0035 (SASRec higher) |
| Katcher's: new test users, F1 (all users) and F2 (users with a co-purchase history) | `99886ac` | +0.0018 trend, +0.0086 confirmed |
| Katcher's: transaction-aware baselines, K1 (TxnPool-T+FW) and K2 (TIFU-KNN-style) | `33e09f8` | -0.0012 n.s., -0.0115 trend (the baseline higher) |
| Katcher's: single-step decomposition, C1 (targets) and C2 (mask) | `f8fc91d` | +0.0023 n.s., -0.0002 n.s. |

Every value is TxnCausal-T+FW minus the other model, except P1 (SASRec variant minus
SASRec-T+FW), C1 (NT-last minus SASRec-T+FW), and C2 (TxnCausal variant minus NT-mean).
The grades of the experiments with more than one primary comparison are those after the
Holm correction within the experiment (Section V-E); the correction changes one grade of
the submitted version, P2, from confirmed to trend. The registered metric is the masked
ranking on Katcher's and REES46 and the unmasked ranking on Instacart. Under the unmasked
ranking, K2 is +0.0165 with all three gates, and F1 is +0.0028 with all three gates.

The development repository holds the research log with these registrations, in Korean,
together with exploratory code that the paper does not report. It is available to editors
and reviewers on request.

## Tests named in the paper

| Test | File | Property |
|---|---|---|
| `test_block_causal` | `tests/test_txn_causal.py` | a transaction state never sees later transactions |
| `test_intra_txn_permutation_invariant` | `tests/test_txn_causal.py` | scores do not depend on the order within a transaction |
| `test_h4_i2_loss_permutation_invariant` | `tests/test_txn_causal.py` | neither does the FW-weighted loss |
| `test_h4_weights_match_definition` | `tests/test_txn_causal.py` | FW |
| `test_causal_future_item_does_not_leak` | `tests/test_sasrec.py` | SASRec's causal mask |
| `test_final2_weights_newest_position` | `tests/test_sasrec.py` | FW on SASRec |
| `test_gru_packed_path_equals_stepping_each_user_alone` | `tests/test_seq_baselines.py` | batched GRU equals a step-by-step recurrence |
| `test_bert_eval_scores_do_not_depend_on_the_target` | `tests/test_seq_baselines.py` | the held-out target cannot leak into BERT4Rec |
| `test_variant_differs_from_its_parent_in_the_position_table_only` | `tests/test_ablation.py` | position variants |
| `test_sasrec_txnpos_still_orders_the_items_of_an_order`, `test_txn_causal_itempos_loses_the_invariance` | `tests/test_ablation.py` | the invariance needs both the positions and the mask |
| `test_bert_txnpos_is_invariant_within_an_order_and_blind_to_the_target` | `tests/test_ablation.py` | BERT4Rec variant |
| `test_ntx_last_is_the_sasrec_encoder_and_readout`, `test_ntx_mean_differs_from_txn_causal_itempos_in_the_mask_only` | `tests/test_revision1.py` | what NT-last and NT-mean differ in from their neighbours |
| `test_ntx_states_do_not_see_the_transaction_they_predict` | `tests/test_revision1.py` | no leak of the predicted transaction |
| `test_ntx_is_not_invariant_within_a_transaction` | `tests/test_revision1.py` | NT-last and NT-mean are not invariant |
| `test_txn_pool_token_is_the_mean_of_the_item_embeddings` | `tests/test_revision1.py` | TxnPool: scores and loss do not depend on the order within a transaction |
| `test_txn_pool_is_causal_over_transactions` | `tests/test_revision1.py` | TxnPool: a state sees no later transaction |
| `test_masking_hands_repeat_targets_to_any_positive_alpha` | `tests/test_tifuknn.py` | the effect of history masking on repeat targets |
| `test_katchers_folds_are_pinned` | `tests/test_folds.py` | the folds of the new test users, by checksum |
| `test_aspublished_returns_bare_header_when_fits`, `test_canonical_cand_map_option_free_and_uniform` | `tests/test_baselines.py` | prompts and candidate texts of ConcurrentBERT-NSP |

## Notes

- This repository was assembled from the development repository by moving files, not by
  rewriting them. Thirty training runs made with the same commands in both repositories
  (23 on Katcher's, among them the models and the folds added in the revision, and 7 on
  Instacart and REES46) and one evaluation of the TIFU-KNN-style baseline give
  byte-identical result files.
- The reports of the analysis scripts were written in Korean in the development
  repository and carry English labels here. Run on the released records, the two versions
  print the same numbers and grades in every table row.
- Scripts, queue files, and result folders named `rev1_*` belong to the revision of the
  paper. Some comments name sections of an internal research plan ("Phase 0-B", "X5",
  "section 6.1"). That document is not part of this repository.
- The item order inside a transaction is the order of the rows of the log. TxnCausal and
  TxnPool do not depend on it; SASRec, GRU4Rec, BERT4Rec, NT-last, and NT-mean do.

## License

The code is released under the MIT License (`LICENSE`). `data/README.md` gives the terms
for the data. `src/mvcp/baselines/_concurrentbert_text.py` is taken from the repository of
Park and Oh (2024).

## Citation

```bibtex
@article{kim2026txncausal,
  author  = {Kim, Jiyeon and Oh, Jangmin},
  title   = {A Transaction-Causal Transformer for Next-Item Recommendation in
             E-Commerce with Co-Purchases},
  journal = {IEEE Access},
  year    = {2026},
  note    = {submitted}
}
```

Contact: Jangmin Oh (jangmin.oh@sungshin.ac.kr)
