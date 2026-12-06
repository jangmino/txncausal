"""TIFU-KNN adapted to next-item ranking (X3b): the
user vector, the neighbours, the prediction, and agreement with the harness."""
import json
import sys

import numpy as np
import pytest

from mvcp.baselines import tifuknn as tk
from mvcp.data import negatives as neg
from mvcp.eval.harness import evaluate


def test_groups_are_as_equal_as_possible_with_the_extra_baskets_newest():
    assert tk.group_sizes(10, 3) == [3, 3, 4]
    assert tk.group_sizes(10, 4) == [2, 2, 3, 3]
    assert tk.group_sizes(6, 3) == [2, 2, 2]
    assert tk.group_sizes(5, 1) == [5]
    assert tk.group_sizes(3, 3) == [1, 1, 1]
    assert tk.group_sizes(2, 7) == [1, 1]            # fewer baskets than groups
    assert tk.group_sizes(0, 3) == []


def test_basket_weights_follow_the_two_level_decay():
    rb, rg = 0.5, 0.25
    # 3 baskets, 2 groups: [b1] | [b2, b3]
    assert np.allclose(tk.basket_weights(3, 2, rb, rg), [rg / 2, rb / 2 / 2, 1 / 2 / 2])
    # one group: within-group decay only, averaged over the baskets
    assert np.allclose(tk.basket_weights(3, 1, rb, rg), [rb ** 2 / 3, rb / 3, 1 / 3])
    # fewer baskets than groups: one basket per group, the newest group has weight 1
    assert np.allclose(tk.basket_weights(2, 7, rb, rg), [rg / 2, 1 / 2])
    assert np.allclose(tk.basket_weights(1, 3, rb, rg), [1.0])
    assert tk.basket_weights(0, 3, rb, rg).shape == (0,)
    # no decay: every basket of a group counts the same
    assert np.allclose(tk.basket_weights(4, 2, 1.0, 1.0), [0.25] * 4)


def test_user_vectors_are_weighted_multi_hot_baskets(make_seq):
    seqs = {0: make_seq(0, [[1, 2], [2], [3, 3]], 5), 1: make_seq(1, [[4]], 1)}
    v = tk.vectors(seqs, 8, m=1, rb=0.5, rg=1.0, with_target=False).toarray()
    assert np.allclose(v[0], [0, 0.25 / 3, 0.25 / 3 + 0.5 / 3, 1 / 3, 0, 0, 0, 0])
    assert np.allclose(v[1], [0, 0, 0, 0, 1, 0, 0, 0])
    # a training user's vector ends with the held-out target as its own basket
    t = tk.vectors(seqs, 8, m=1, rb=0.5, rg=1.0, with_target=True).toarray()
    assert np.allclose(t[1], [0, 0.5, 0, 0, 0.25, 0, 0, 0])
    assert tk.baskets(seqs[0], with_target=True) == [[1, 2], [2], [3, 3], [5]]


def test_neighbours_are_nearest_in_euclidean_distance_with_ties_by_order(make_seq):
    train = {i: make_seq(i, [[it]], 9) for i, it in enumerate([1, 2, 1, 3])}
    val = {10: make_seq(10, [[1]], 2)}
    vt = tk.vectors(train, 10, 1, 1.0, 1.0, with_target=False)
    ve = tk.vectors(val, 10, 1, 1.0, 1.0, with_target=False)
    order = tk.neighbour_order(ve, vt, kmax=4)
    assert order.tolist() == [[0, 2, 1, 3]]          # distance 0, 0, sqrt2, sqrt2
    sums = tk.neighbour_sums(order, vt, [1, 2, 3, 100])
    assert sums[1][0].tolist() == vt[0].toarray()[0].tolist()
    assert np.allclose(sums[3][0], vt[[0, 2, 1]].toarray().sum(0))
    assert np.allclose(sums[100][0], vt.toarray().sum(0))       # k capped at 4 users
    p = tk.predict(ve, sums[2], 2, 4, alpha=0.25)
    assert np.allclose(p[0], 0.25 * ve.toarray()[0] + 0.75 * vt[[0, 2]].toarray().mean(0))
    p = tk.predict(ve, sums[100], 100, 4, alpha=0.0)
    assert np.allclose(p[0], vt.toarray().mean(0))


def _synth():
    from test_train_smoke import _synth
    return _synth(80, 30, seed=1), _synth(40, 30, seed=2)


@pytest.mark.parametrize("cfg", [(5, 1, 0.5, 1.0, 0.5), (20, 2, 0.9, 0.7, 0.0),
                                 (10, 3, 1.0, 0.3, 1.0), (300, 2, 0.7, 0.7, 0.9)])
def test_fast_ndcg_equals_the_harness(cfg):
    train, val = _synth()
    k, m, rb, rg, alpha = cfg
    vt = tk.vectors(train, 30, m, rb, rg, with_target=True)
    ve = tk.vectors(val, 30, m, rb, rg, with_target=False)
    p = tk.predict(ve, tk.neighbour_sums(tk.neighbour_order(ve, vt, k), vt, [k])[k],
                   k, len(train), alpha)
    fast = tk.fast_ndcg(p, val)
    res = tk.run(train, val, 30, k, m, rb, rg, alpha,
                 neg.build(val, 30, 0, "corrected", n=10))
    assert [r.user_idx for r in res["per_user"]] == list(val)
    assert np.allclose(fast["full"], [r.full["ndcg@10"] for r in res["per_user"]])
    assert np.allclose(fast["full_nomask"],
                       [r.full_nomask["ndcg@10"] for r in res["per_user"]])
    assert np.isclose(fast["full"].mean(), res["full_catalog"]["overall"]["ndcg@10"])


def test_masking_hands_repeat_targets_to_any_positive_alpha():
    """Under history masking the target is the only history item left among the
    candidates, so the user's own vector ranks a repeat target first."""
    train, val = _synth()
    rep = np.array([s.repeat for s in val.values()])
    assert rep.any()
    res = tk.run(train, val, 30, 10, 2, 0.9, 0.7, 1.0, neg.build(val, 30, 0, "corrected", n=10))
    full = np.array([r.full["ndcg@10"] for r in res["per_user"]])
    assert np.all(full[rep] == 1.0)


def test_tune_covers_the_grid_and_picks_the_first_of_the_best():
    train, val = _synth()
    grid = {"k": (5, 20), "m": (1, 2), "rb": (0.5, 1.0), "rg": (0.5, 1.0), "alpha": (0.0, 0.5)}
    rows = tk.tune(train, val, 30, grid)
    assert len(rows) == 2 * 2 * (2 * 1 + 2 * 2)            # m = 1 keeps one r_g
    assert all(r["rg"] == 1.0 for r in rows if r["m"] == 1)
    top = tk.best(rows)
    assert top["full_overall"] == max(r["full_overall"] for r in rows)
    tied = [dict(r, full_overall=1.0) for r in rows]
    assert tk.best(tied) == min(tied, key=lambda r: (r["k"], r["m"], r["rb"], r["rg"], r["alpha"]))
    again = tk.tune(train, val, 30, grid)
    assert rows == again                                     # deterministic


def test_cli_writes_the_same_files_as_a_model_run(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import mvcp.pipeline as pipeline
    train, val = _synth()
    from test_train_smoke import _synth as synth
    test = synth(40, 30, seed=3)
    # 30 items cannot give 49 negatives: the catalog here has 100
    monkeypatch.setattr(pipeline, "load_bundle", lambda *a, **k: SimpleNamespace(
        seqs={"train": train, "val": val, "test": test}, num_items=100, cold_users=set()))
    monkeypatch.setattr(sys, "argv", ["tifuknn", "eval", "--split", "test", "--k", "10",
                                      "--m", "2", "--rb", "0.9", "--rg", "0.7",
                                      "--alpha", "0.5", "--out", str(tmp_path)])
    tk.main()
    out = json.loads((tmp_path / "tifuknn_seed0.json").read_text())
    assert out["eval_split"] == "test" and out["full_catalog"]["overall"]["n"] == 40
    assert out["config"] == {"k": 10, "m": 2, "rb": 0.9, "rg": 0.7, "alpha": 0.5}
    assert (tmp_path / "per_user" / "tifuknn_seed0.json.gz").exists()
