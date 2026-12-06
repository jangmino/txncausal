"""Re-drawn user splits for X5: fold 0 is the original
test set and never a test fold; folds 1..4 partition the other users; with fold j as the
test users, fold (j mod 4) + 1 validates and the rest trains."""
import hashlib
import json
import sys

import pytest

from mvcp import cli
from mvcp.data.folds import FOLD_SEED, N_FOLDS, fold_users, refold


def _splits(n_train=41, n_val=13, n_test=14):
    from test_train_smoke import _synth
    seqs = _synth(n_train + n_val + n_test, 100, seed=5)   # 100 items: room for 49 negatives
    users = list(seqs)
    cut = (n_train, n_train + n_val)
    return {"train": {u: seqs[u] for u in users[:cut[0]]},
            "val": {u: seqs[u] for u in users[cut[0]:cut[1]]},
            "test": {u: seqs[u] for u in users[cut[1]:]}}


def test_folds_partition_the_original_train_and_val_users():
    seqs = _splits()
    folds = fold_users(seqs)
    assert sorted(folds) == [0, 1, 2, 3, 4] and N_FOLDS == 4
    assert folds[0] == sorted(seqs["test"])
    pool = sorted(set(seqs["train"]) | set(seqs["val"]))
    assert sorted(u for j in range(1, 5) for u in folds[j]) == pool        # exact cover
    assert [len(folds[j]) for j in range(1, 5)] == [14, 14, 13, 13]         # 54 users
    assert fold_users(seqs) == folds                                        # seeded
    assert folds[1] != pool[:14]                                            # shuffled


@pytest.mark.parametrize("fold", [1, 2, 3, 4])
def test_refold_roles_and_sizes(fold):
    seqs = _splits()
    folds, new = fold_users(seqs), refold(seqs, fold)
    val = fold % 4 + 1
    assert list(new["test"]) == folds[fold] and list(new["val"]) == folds[val]
    assert set(new["train"]) == {u for k in folds if k not in (fold, val) for u in folds[k]}
    assert set(folds[0]) <= set(new["train"])              # the old test users only train
    assert not (set(new["train"]) & set(new["val"]) or set(new["train"]) & set(new["test"])
                or set(new["val"]) & set(new["test"]))
    every = {u: s for sp in seqs.values() for u, s in sp.items()}
    assert sum(len(v) for v in new.values()) == len(every)
    assert all(s is every[u] for sp in new.values() for u, s in sp.items())  # same objects
    assert all(list(sp) == sorted(sp) for sp in new.values())               # fixed order


def test_every_other_user_is_a_test_user_exactly_once():
    seqs = _splits()
    tested = [u for j in (1, 2, 3, 4) for u in refold(seqs, j)["test"]]
    assert sorted(tested) == sorted(set(seqs["train"]) | set(seqs["val"]))


def test_refold_rejects_other_folds():
    for bad in (0, 5):
        with pytest.raises(ValueError):
            refold(_splits(), bad)


def test_katchers_folds_are_pinned(real_bundle):
    """The assignment every machine must reproduce (seed 20261128)."""
    assert FOLD_SEED == 20261128
    folds = fold_users(real_bundle.seqs)
    assert [len(folds[j]) for j in range(5)] == [3358, 3358, 3357, 3357, 3357]
    sha = {j: hashlib.sha256(json.dumps(folds[j]).encode()).hexdigest()[:16] for j in folds}
    assert sha == {0: "19981bdb566188d6", 1: "f1d334b531b0c10a", 2: "8fb8c3faaac16b33",
                   3: "85889f66622355a6", 4: "63a1c1edd9c69d43"}
    for j in (1, 2, 3, 4):
        new = refold(real_bundle.seqs, j)
        assert len(new["train"]) in (10072, 10073) and len(new["val"]) in (3357, 3358)


# ---------------------------------------------------------------- mvcp-train --fold

def _name(argv):
    return cli._result_name(cli._train_parser().parse_args(argv))


def test_fold_suffixes_the_result_name():
    assert _name(["--model", "sasrec"]) == "sasrec"
    assert _name(["--model", "sasrec_final2", "--lr", "0.00025", "--dim", "128",
                  "--dropout", "0.5", "--fold", "3"]) == \
        "sasrec_final2_lr0.00025_d128_do0.5_fold3"
    assert _name(["--model", "sasrec", "--fold", "1", "--eval-split", "val"]) == \
        "sasrec_fold1_val"


@pytest.mark.parametrize("extra", [["--data", "instacart_all"], ["--negatives", "published"]])
def test_fold_needs_katchers_and_corrected_negatives(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["mvcp-train", "--model", "sasrec", "--fold", "1"] + extra)
    with pytest.raises(SystemExit):
        cli.train()


def test_fold_run_trains_validates_and_tests_on_the_refolded_users(monkeypatch, tmp_path):
    from types import SimpleNamespace
    seqs = _splits()
    monkeypatch.setattr(cli, "_bundle", lambda *a, **k: SimpleNamespace(
        seqs=dict(seqs), num_items=100, cold_users=set()))
    monkeypatch.setattr(cli, "load_config", lambda *a: {
        "dim": 16, "nhead": 2, "num_layers": 1, "dropout": 0.1, "lr": 1e-2,
        "weight_decay": 0.0, "epochs": 2, "batch_size": 16, "eval_every": 1,
        "patience": 3, "device": "cpu"})
    seen = {}
    real_train, real_eval = cli.train_model, cli.evaluate
    monkeypatch.setattr(cli, "train_model", lambda m, c, tr, va, *a, **k: (
        seen.update(train=set(tr), val=set(va)), real_train(m, c, tr, va, *a, **k))[1])
    monkeypatch.setattr(cli, "evaluate", lambda m, s, *a, **k: (
        seen.update(test=set(s)), real_eval(m, s, *a, **k))[1])
    monkeypatch.setattr(sys, "argv", ["mvcp-train", "--model", "sasrec", "--fold", "2",
                                      "--out", str(tmp_path)])
    cli.train()
    want = refold(seqs, 2)
    assert seen == {k: set(v) for k, v in want.items()}
    out = json.loads((tmp_path / "sasrec_fold2_seed0.json").read_text())
    assert out["fold"] == 2 and out["full_catalog"]["overall"]["n"] == len(want["test"])
    assert (tmp_path / "per_user" / "sasrec_fold2_seed0.json.gz").exists()
