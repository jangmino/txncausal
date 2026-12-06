"""Revision-1 X4: training and inference cost of the main-table models on Katcher's
(section 6.2). Run it with the GPU otherwise idle.

Per model at its selected hyperparameters (seed 100, the trainer's own inner loop and
batch sizes): parameter count (also at dim 128), seconds per training epoch (mean of
epochs 2-6), seconds per validation pass, seconds to score all 3,358 test users (model
forward to the 1,608 catalog scores; no metric is computed) and peak GPU memory. Each
measurement is repeated --reps times in fresh models. The stopping epoch and the run's
total training time come from the existing 20 test runs (seeds 100-119): median epochs
run x (epoch + validation pass).

    uv run python scripts/rev1_cost.py --json results/rev1_katchers/x4_cost.json
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from mvcp.data import negatives as neg
from mvcp.eval.harness import evaluate
from mvcp.models.registry import build_model
from mvcp.pipeline import load_bundle
from mvcp.utils.config import load_config
from mvcp.utils.seed import make_rng, seed_everything

# label -> (model, dim, dropout, lr, extra build kwargs, folder of the existing test runs)
MODELS = {
    "GRU4Rec-T+FW": ("gru4rec_final2", 256, 0.3, 5e-4, {}, "bl_katchers",
                     "gru4rec_final2_lr0.0005_d256_do0.3"),
    "BERT4Rec-T": ("bert4rec", 256, 0.5, 1e-3, {"mask_prob": 0.4}, "bl_katchers",
                   "bert4rec_lr0.001_d256_do0.5_mp0.4"),
    "SASRec-T+FW": ("sasrec_final2", 128, 0.5, 2.5e-4, {}, "beat",
                    "sasrec_final2_lr0.00025_d128_do0.5"),
    "TxnCausal-T+FW": ("txf_txn_causal_final2", 128, 0.3, 2.5e-4, {}, "beat",
                       "txf_txn_causal_final2_lr0.00025_d128_do0.3"),
}
SEED, EPOCHS = 100, 6


def sync() -> None:
    torch.cuda.synchronize()


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def measure(spec, b, tcfg, dcfg, dev) -> dict:
    name, dim, dropout, lr, extra = spec[:5]
    seed_everything(SEED)
    model, collator = build_model(name, b.num_items, dim=dim,
                                  max_seq_len=dcfg.get("max_seq_len", 64),
                                  max_num_txn=dcfg.get("max_num_txn", 52), nhead=tcfg["nhead"],
                                  num_layers=tcfg["num_layers"], dropout=dropout, **extra)
    seed_everything(SEED)
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=tcfg["weight_decay"])
    rng = make_rng(SEED, "shuffle")
    train, val, test = b.seqs["train"], b.seqs["val"], b.seqs["test"]
    val_neg = neg.build(val, b.num_items, SEED, mode="corrected")
    users = list(train)
    torch.cuda.reset_peak_memory_stats()
    t_epoch, t_val = [], []
    for _ in range(EPOCHS):
        model.train()
        order = users.copy()
        rng.shuffle(order)
        sync()
        t0 = time.perf_counter()
        for i in range(0, len(order), tcfg["batch_size"]):
            batch = collator([train[u] for u in order[i:i + tcfg["batch_size"]]])
            batch = {k: v.to(dev) for k, v in batch.items()}
            loss = model.train_loss(batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sync()
        t_epoch.append(time.perf_counter() - t0)
        model.eval()
        t0 = time.perf_counter()
        evaluate(model, val, collator, val_neg, b.num_items, device=dev, batch_size=256)
        sync()
        t_val.append(time.perf_counter() - t0)
    mem_train = torch.cuda.max_memory_allocated() / 2**20
    # inference: scores of every test user (collate + forward), no metric
    model.eval()
    tu = list(test)

    @torch.no_grad()
    def score_all(bs: int) -> float:
        sync()
        t0 = time.perf_counter()
        for i in range(0, len(tu), bs):
            batch = collator([test[u] for u in tu[i:i + bs]])
            model({k: v.to(dev) for k, v in batch.items()}).cpu()
        sync()
        return time.perf_counter() - t0

    score_all(256)                                          # warm-up
    torch.cuda.reset_peak_memory_stats()
    t_inf = [score_all(256) for _ in range(5)]
    mem_inf = torch.cuda.max_memory_allocated() / 2**20
    t_inf1 = [score_all(1) for _ in range(2)]
    return {"params": n_params(model), "epoch_s": float(np.mean(t_epoch[1:])),
            "val_pass_s": float(np.mean(t_val[1:])), "infer_all_s": float(np.median(t_inf)),
            "infer_bs1_all_s": float(np.median(t_inf1)), "n_test": len(tu),
            "mem_train_mib": mem_train, "mem_infer_mib": mem_inf}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--json", default="results/rev1_katchers/x4_cost.json")
    a = ap.parse_args()
    tcfg, dcfg = load_config("configs/train/default.yaml"), load_config("configs/data/katchers.yaml")
    dev = tcfg["device"]
    b = load_bundle("data")
    out = {"env": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                   "cudnn": torch.backends.cudnn.version(), "python": platform.python_version(),
                   "cpu": platform.processor() or platform.machine(),
                   "batch_size": tcfg["batch_size"], "eval_batch_size": 256,
                   "n_train": len(b.seqs["train"]), "n_val": len(b.seqs["val"]),
                   "num_items": b.num_items}, "models": {}}
    for label, spec in MODELS.items():
        reps = [measure(spec, b, tcfg, dcfg, dev) for _ in range(a.reps)]
        m128, _ = build_model(spec[0], b.num_items, dim=128, nhead=tcfg["nhead"],
                              num_layers=tcfg["num_layers"], dropout=spec[2], **spec[4])
        runs = [json.loads(Path("results", spec[5], f"{spec[6]}_seed{s}.json").read_text())
                for s in range(100, 120)]
        best = [max(r["history"], key=lambda e: e["val_score"])["epoch"] for r in runs]
        ran = [r["history"][-1]["epoch"] for r in runs]
        agg = {k: float(np.mean([r[k] for r in reps])) for k in reps[0]}
        agg.update({k + "_range": [float(min(r[k] for r in reps)), float(max(r[k] for r in reps))]
                    for k in ("epoch_s", "val_pass_s", "infer_all_s", "infer_bs1_all_s")})
        agg.update(dim=spec[1], params=reps[0]["params"], params_d128=n_params(m128),
                   best_epoch_median=float(np.median(best)), epochs_run_median=float(np.median(ran)),
                   epochs_run_range=[int(min(ran)), int(max(ran))],
                   train_total_s=float(np.median(ran)) * (agg["epoch_s"] + agg["val_pass_s"]),
                   infer_ms_per_user=1000 * agg["infer_all_s"] / reps[0]["n_test"],
                   infer_bs1_ms_per_user=1000 * agg["infer_bs1_all_s"] / reps[0]["n_test"])
        out["models"][label] = agg
        print(label, json.dumps(agg), flush=True)
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
