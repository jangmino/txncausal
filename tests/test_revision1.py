"""Revision 1 models.

X1  sasrec_ntx / sasrec_ntx_mean: SASRec's positions and item-causal mask with TxnCausal's
    next-transaction targets -- the two models between SASRec and TxnCausal with item
    positions, so that targets, readout and mask change one at a time.
X2  *_final{1.5,3,4}: the final-target weight as the only difference to *_final2.
X3a txn_pool: one token per transaction (mean of item embeddings), causal over
    transactions, next-transaction targets.

The existing names are untouched (their outputs were compared bit for bit before and
after the change; see the plan, section 5).
"""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mvcp.data import negatives as neg
from mvcp.eval.harness import evaluate
from mvcp.models.registry import RUNGS, build_model
from mvcp.train.loop import TrainConfig, train_model

TXNS = [[10, 11, 12], [20], [30, 31]]
SINGLES = [[10], [11], [12], [20]]          # no co-purchase: every transaction has one item
NTX = ["sasrec_ntx", "sasrec_ntx_final2", "sasrec_ntx_mean", "sasrec_ntx_mean_final2"]
NEW = NTX + ["txn_pool", "txn_pool_final2"]


def _build(name, L=16):
    torch.manual_seed(0)
    model, col = build_model(name, num_items=100, dim=32, max_seq_len=L, max_num_txn=8)
    model.eval()
    return model, col


def _hidden(model, batch):
    with torch.no_grad():
        return model.encoder.hidden_states(model.item_embedding, batch)


def _user(model, batch):
    with torch.no_grad():
        return model.user_embedding(batch)


def _loss(model, batch):
    with torch.no_grad():
        return model.train_loss(batch)


# ---------------------------------------------------------------- X1: definitions

def test_ntx_last_is_the_sasrec_encoder_and_readout(toy_user, make_seq):
    """SASRec -> NT-last changes the training targets only: same parameters, same
    initial weights at a seed, same hidden states, same user representation."""
    ntx, col = _build("sasrec_ntx")
    sas, sas_col = _build("sasrec")
    a, b = ntx.state_dict(), sas.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    users = [toy_user, make_seq(1, SINGLES, 40), make_seq(2, [[7, 8]], 9)]
    batch, sas_batch = col(users), sas_col(users)
    assert torch.equal(_hidden(ntx, batch), _hidden(sas, sas_batch))
    assert torch.equal(_user(ntx, batch), _user(sas, sas_batch))
    with torch.no_grad():
        assert torch.equal(ntx(batch), sas(sas_batch))            # the score vectors


@pytest.mark.parametrize("name", NTX)
def test_ntx_keeps_the_next_txn_targets_of_txn_causal(name, toy_user):
    col, parent_col = _build(name)[1], _build("txf_txn_causal")[1]
    a, b = col([toy_user]), parent_col([toy_user])
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert list(zip(a["ntx_k"].tolist(), a["ntx_item"].tolist())) == \
        [(0, 20), (1, 30), (1, 31), (2, 40)]


def test_ntx_mean_differs_from_txn_causal_itempos_in_the_mask_only(make_seq):
    """NT-mean -> TxnCausal with item positions changes the attention mask only. The two
    masks coincide when no transaction has two items, and differ otherwise."""
    assert {k: v for k, v in RUNGS["sasrec_ntx_mean"].items() if k != "mask"} == \
        RUNGS["txf_txn_causal_itempos"]
    ntx, col = _build("sasrec_ntx_mean")
    blk, _ = _build("txf_txn_causal_itempos")
    a, b = ntx.state_dict(), blk.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    singles = col([make_seq(0, SINGLES, 40)])
    assert torch.equal(_user(ntx, singles), _user(blk, singles))
    assert torch.equal(_loss(ntx, singles), _loss(blk, singles))
    multi = col([make_seq(0, TXNS, 40)])
    assert not torch.allclose(_user(ntx, multi), _user(blk, multi), atol=1e-4)


def test_ntx_last_and_mean_differ_in_the_readout_only(make_seq):
    """Same parameters and hidden states; a one-item transaction's mean is its last
    token, so the two coincide without co-purchases."""
    assert {k: v for k, v in RUNGS["sasrec_ntx"].items() if k != "readout"} == \
        RUNGS["sasrec_ntx_mean"]
    last, col = _build("sasrec_ntx")
    mean, _ = _build("sasrec_ntx_mean")
    multi, singles = col([make_seq(0, TXNS, 40)]), col([make_seq(0, SINGLES, 40)])
    assert torch.equal(_hidden(last, multi), _hidden(mean, multi))
    assert torch.allclose(_user(last, singles), _user(mean, singles), atol=1e-6)
    assert torch.allclose(_loss(last, singles), _loss(mean, singles), atol=1e-6)
    assert not torch.allclose(_user(last, multi), _user(mean, multi), atol=1e-4)


# ---------------------------------------------------------------- X1: mask and leakage

@pytest.mark.parametrize("name", ["sasrec_ntx", "sasrec_ntx_mean"])
def test_ntx_is_item_causal(name, make_seq):
    """A token sees earlier tokens only -- not even later tokens of its own transaction
    (the block-causal mask lets it see those)."""
    model, col = _build(name)
    a = col([make_seq(0, TXNS, 40)])
    b = col([make_seq(0, [[10, 11, 12], [20], [30, 55]], 40)])     # newest token changed
    ha, hb = _hidden(model, a), _hidden(model, b)
    assert torch.allclose(ha[:, :-1], hb[:, :-1], atol=1e-6)
    assert not torch.allclose(ha[:, -1], hb[:, -1], atol=1e-4)


@pytest.mark.parametrize("name", ["sasrec_ntx", "sasrec_ntx_mean"])
def test_ntx_states_do_not_see_the_transaction_they_predict(name, make_seq):
    model, col = _build(name)
    a = col([make_seq(0, TXNS, 40)])
    b = col([make_seq(0, [[10, 11, 12], [20], [77, 78]], 40)])     # last transaction changed
    sa = model.encoder.txn_states(_hidden(model, a), a, model.item_embedding)
    sb = model.encoder.txn_states(_hidden(model, b), b, model.item_embedding)
    assert torch.allclose(sa[0, :2], sb[0, :2], atol=1e-6)         # states of txns 1, 2
    assert not torch.allclose(sa[0, 2], sb[0, 2], atol=1e-4)
    assert torch.equal(sa[0, 3:], torch.zeros_like(sa[0, 3:]))     # absent transactions


@pytest.mark.parametrize("name", ["sasrec_ntx", "sasrec_ntx_mean"])
def test_ntx_is_not_invariant_within_a_transaction(name, make_seq):
    """Diagnostic variants: the item-causal mask reads the listing order again."""
    model, col = _build(name)
    a = _user(model, col([make_seq(0, TXNS, 40)]))
    b = _user(model, col([make_seq(0, [[10, 11, 12], [20], [31, 30]], 40)]))
    assert not torch.allclose(a, b, atol=1e-4)


# ---------------------------------------------------------------- X1: loss and readout

def test_ntx_last_loss_is_ce_from_each_transactions_last_token(toy_user):
    """Transaction k's last token predicts every item of transaction k+1; the newest
    token predicts the held-out target, weighted by lambda under FW."""
    for name, lam in (("sasrec_ntx", 1.0), ("sasrec_ntx_final2", 2.0)):
        model, col = _build(name)
        batch = col([toy_user])
        h = _hidden(model, batch)[0]                               # (L,D), right-aligned
        table = model.item_embedding.weight[1:]
        # tokens 10 11 12 | 20 | 30 31 sit at positions -6..-1
        pairs = [(-4, 20, 1.0), (-3, 30, 1.0), (-3, 31, 1.0), (-1, 40, lam)]
        ce = torch.stack([F.cross_entropy((h[p] @ table.t())[None], torch.tensor([t]))
                          for p, t, _ in pairs])
        w = torch.tensor([x for _, _, x in pairs])
        assert torch.allclose(_loss(model, batch), (w * ce).sum() / w.sum(), atol=1e-6)


@pytest.mark.parametrize("name", NTX)
def test_ntx_readout_is_the_last_training_state(name, toy_user):
    model, col = _build(name)
    batch = col([toy_user])
    states = model.encoder.txn_states(_hidden(model, batch), batch, model.item_embedding)
    assert torch.allclose(_user(model, batch), states[:, 2], atol=1e-6)


# ---------------------------------------------------------------- X2: lambda names

@pytest.mark.parametrize("name,parent,lam", [
    ("sasrec_final1.5", "sasrec_final2", 1.5), ("sasrec_final3", "sasrec_final2", 3.0),
    ("sasrec_final4", "sasrec_final2", 4.0),
    ("txf_txn_causal_final1.5", "txf_txn_causal_final2", 1.5),
    ("txf_txn_causal_final3", "txf_txn_causal_final2", 3.0),
    ("txf_txn_causal_final4", "txf_txn_causal_final2", 4.0),
])
def test_lambda_names_change_the_final_weight_only(name, parent, lam, toy_user):
    assert {**RUNGS[name], "final_weight": 2.0} == RUNGS[parent]
    model, col = _build(name)
    base, _ = _build(parent)
    assert model.final_weight == lam
    a, b = model.state_dict(), base.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    batch = col([toy_user])
    assert torch.equal(_user(model, batch), _user(base, batch))    # scoring is unchanged
    assert not torch.allclose(_loss(model, batch), _loss(base, batch), atol=1e-6)


# ---------------------------------------------------------------- X3a: txn_pool

def test_txn_pool_is_txn_hier_without_the_set_layer():
    assert {k: v for k, v in RUNGS["txn_pool"].items() if k != "set_layer"} == \
        RUNGS["txf_txn_hier"]
    pool, hier = _build("txn_pool")[0].state_dict(), _build("txf_txn_hier")[0].state_dict()
    assert set(hier) - set(pool) == {k for k in hier if k.startswith("encoder.set_layer.")}
    assert set(pool) <= set(hier)
    assert all(pool[k].shape == hier[k].shape for k in pool)


def test_txn_pool_token_is_the_mean_of_the_item_embeddings(make_seq):
    """Two histories whose transactions have the same embedding means are the same
    input: here, the same sets listed in another order, and a duplicated membership."""
    model, col = _build("txn_pool")
    a = col([make_seq(0, TXNS, 40)])
    b = col([make_seq(0, [[12, 10, 11], [20], [31, 30]], 40)])
    assert torch.allclose(_user(model, a), _user(model, b), atol=1e-5)
    assert torch.allclose(_loss(model, a), _loss(model, b), atol=1e-5)
    c = col([make_seq(0, [[10, 11], [12], [30]], 40)])              # another grouping
    d = col([make_seq(0, [[10], [11, 12], [30]], 40)])
    assert not torch.allclose(_user(model, c), _user(model, d), atol=1e-4)


def test_txn_pool_is_causal_over_transactions(make_seq):
    model, col = _build("txn_pool")
    s1 = _hidden(model, col([make_seq(0, TXNS, 40)]))[0]
    s2 = _hidden(model, col([make_seq(0, [[10, 11, 12], [20], [30, 55]], 40)]))[0]
    assert torch.allclose(s1[:2], s2[:2], atol=1e-6)
    assert not torch.allclose(s1[2], s2[2], atol=1e-4)


def test_txn_pool_readout_targets_and_final_weight(toy_user):
    model, col = _build("txn_pool")
    fw, _ = _build("txn_pool_final2")
    b = col([toy_user])
    assert torch.allclose(_user(model, b), _hidden(model, b)[:, 2], atol=1e-6)
    assert list(zip(b["ntx_k"].tolist(), b["ntx_item"].tolist())) == \
        [(0, 20), (1, 30), (1, 31), (2, 40)]
    s = _hidden(fw, b)[0]
    table = fw.item_embedding.weight[1:]
    ce = torch.stack([F.cross_entropy((s[k] @ table.t())[None], torch.tensor([t]))
                      for k, t in ((0, 20), (1, 30), (1, 31), (2, 40))])
    w = torch.tensor([1.0, 1.0, 1.0, 2.0])
    assert torch.allclose(_loss(fw, b), (w * ce).sum() / w.sum(), atol=1e-6)


# ---------------------------------------------------------------- all new models

@pytest.mark.parametrize("name", NEW)
def test_empty_history_and_finite_grads(name, make_seq):
    model, col = _build(name)
    b = col([make_seq(0, [], 5), make_seq(1, [[10, 11], [20]], 40)])
    u = _user(model, b)
    assert torch.equal(u[0], torch.zeros_like(u[0])) and torch.isfinite(u).all()
    model.train()
    loss = model.train_loss(b)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("name", NEW)
def test_left_padding_does_not_change_scores_or_loss(name, toy_user):
    short, long_ = _build(name, L=8), _build(name, L=16)
    long_[0].load_state_dict({k: v for k, v in short[0].state_dict().items()
                              if k != "encoder.pos_emb.weight"}, strict=False)
    table = short[0].encoder.pos_emb.weight
    with torch.no_grad():
        long_[0].encoder.pos_emb.weight[:table.shape[0]] = table
    assert torch.allclose(_user(short[0], short[1]([toy_user])),
                          _user(long_[0], long_[1]([toy_user])), atol=1e-5)
    assert torch.allclose(_loss(short[0], short[1]([toy_user])),
                          _loss(long_[0], long_[1]([toy_user])), atol=1e-5)


@pytest.mark.parametrize("name", NEW)
def test_train_eval_smoke(name):
    from test_train_smoke import _synth
    num_items = 30
    tr, va, te = (_synth(n, num_items, seed=s) for n, s in ((60, 1), (20, 2), (20, 3)))
    cfg = TrainConfig(lr=1e-2, epochs=4, batch_size=16, eval_every=2, patience=3, seed=0)
    infos = []
    for _ in range(2):                                 # the same seed: the same run
        torch.manual_seed(0)
        model, col = build_model(name, num_items, dim=16, max_seq_len=16, max_num_txn=8)
        infos.append(train_model(model, col, tr, va,
                                 neg.build(va, num_items, 0, "corrected", n=10),
                                 num_items, cfg))
    assert np.isfinite(infos[0]["best_val_score"]) and infos[0] == infos[1]
    model.eval()
    res = evaluate(model, te, col, neg.build(te, num_items, 0, "corrected", n=10),
                   num_items, ks=(1, 5, 10))
    assert res["n_users"] == 20
