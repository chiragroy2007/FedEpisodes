"""Unit tests: episode sampling determinism and adaptive n_way, BWT/FWT
hand-computed values, byte accounting, NT-Xent scale invariance, plug-in
loss/miner factories, and prototypical episode accuracy."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from fedepisodes.data import Episode, EpisodeSampler
from fedepisodes.eval import (
    backward_transfer,
    episode_accuracy,
    evaluate_tasks,
    forward_transfer,
    state_dict_bytes,
)
from fedepisodes.losses import NTXentLoss, make_loss, make_miner


def test_episode_sampler_deterministic_under_fixed_seed():
    labels = np.repeat(np.arange(10), 20)
    s1 = EpisodeSampler(labels, n_way=5, k_shot=2, q_query=3, seed=7)
    s2 = EpisodeSampler(labels, n_way=5, k_shot=2, q_query=3, seed=7)
    e1 = s1.sample(4)
    e2 = s2.sample(4)
    assert len(e1) == len(e2) == 4
    for a, b in zip(e1, e2):
        assert np.array_equal(a.support_idx, b.support_idx)
        assert np.array_equal(a.support_y, b.support_y)
        assert np.array_equal(a.query_idx, b.query_idx)
        assert np.array_equal(a.query_y, b.query_y)


def test_episode_sampler_n_way_override():
    labels = np.repeat(np.arange(10), 20)
    s = EpisodeSampler(labels, n_way=5, k_shot=1, q_query=1, seed=0)
    eps = s.sample(3, rng=np.random.default_rng(0), n_way=3)
    assert len(eps) == 3
    for e in eps:
        assert len(set(e.support_y.tolist())) == 3
    with pytest.raises(ValueError):
        s.sample(1, rng=np.random.default_rng(0), n_way=11)
    with pytest.raises(ValueError):
        s.sample(1, rng=np.random.default_rng(0), n_way=1)


def test_episode_sampler_validation():
    labels = np.repeat(np.arange(10), 20)
    with pytest.raises(ValueError):
        EpisodeSampler(labels, n_way=11, k_shot=1, q_query=1)
    # k_shot + q_query exceeding the per-class count is caught at sample()
    # time against the (possibly restricted) pool.
    with pytest.raises(ValueError):
        EpisodeSampler(labels, n_way=5, k_shot=15, q_query=10).sample(1)
    with pytest.raises(ValueError):
        EpisodeSampler(labels, n_way=5, k_shot=1, q_query=1).sample(0)
    sampler = EpisodeSampler(labels, n_way=5, k_shot=2, q_query=2)
    with pytest.raises(ValueError):
        sampler.sample(1, restrict_classes=[0, 1, 2])  # only 3 classes < n_way


def test_bwt_matches_hand_computed_value():
    acc = np.array(
        [
            [0.5, 0.4],
            [0.7, 0.6],
            [0.6, 0.8],
        ]
    )
    arrivals = [0, 1]
    # task0: 0.6 - 0.5 = 0.1 ; task1: 0.8 - 0.6 = 0.2 -> mean 0.15
    assert backward_transfer(acc, arrivals) == pytest.approx(0.15)


def test_fwt_matches_hand_computed_value():
    acc = np.array(
        [
            [0.5, 0.4],
            [0.7, 0.6],
            [0.6, 0.8],
        ]
    )
    arrivals = [0, 1]
    # task0: 0.5 - 0.5 = 0.0 ; task1: 0.6 - 0.4 = 0.2 -> mean 0.1
    assert forward_transfer(acc, arrivals) == pytest.approx(0.1)


def test_bwt_fwt_skip_nan_entries():
    acc = np.array([[0.5, np.nan], [0.7, np.nan]])
    assert backward_transfer(acc, [0, 1]) == 0.2  # only task 0 contributes
    assert forward_transfer(acc, [0, 1]) == 0.2


def test_state_dict_bytes_matches_serialized_tensor_sizes():
    sd = {
        "a": torch.zeros(10, 10),                 # 100 * 4 = 400 bytes
        "b": torch.zeros(3, dtype=torch.int64),   # 3 * 8 = 24 bytes
        "c": torch.zeros((), dtype=torch.float32),  # 4 bytes
    }
    assert state_dict_bytes(sd) == 400 + 24 + 4


def test_ntxent_is_scale_invariant_under_unit_normalization():
    torch.manual_seed(0)
    emb = torch.randn(8, 4)
    y = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    loss = NTXentLoss()
    a = loss(emb, y)
    b = loss(emb * 10.0, y)
    assert torch.allclose(a, b, atol=1e-5)
    assert torch.isfinite(a)


def test_make_loss_rejects_unknown_and_missing_plugins():
    with pytest.raises(ValueError):
        make_loss("bogus")
    with pytest.raises(ValueError):
        make_loss("pml:NoSuchLoss")
    with pytest.raises(ValueError):
        make_miner("bogus")
    with pytest.raises(ValueError):
        make_miner("pml:NoSuchMiner")


def test_make_loss_lightly_ntxent():
    pytest.importorskip("lightly")
    loss = make_loss("lightly:NTXentLoss")
    emb = torch.randn(6, 4)
    y = torch.arange(3).repeat(2)
    assert torch.isfinite(loss(emb, y))


def test_make_miner_pml():
    pytest.importorskip("pytorch_metric_learning")
    miner = make_miner("pml:MultiSimilarityMiner")
    emb = torch.randn(6, 4)
    y = torch.tensor([0, 0, 1, 1, 2, 2])
    out = miner(emb, y)
    assert out is not None


class _Identity(nn.Module):
    def forward(self, x):
        return x


def test_episode_accuracy_perfect_on_separated_embeddings():
    # Orthogonal one-hot "embeddings": nearest-prototype is exact.
    e1, e2, e3 = np.eye(3, dtype=np.float32)
    images = np.stack([e1] * 4 + [e2] * 4 + [e3] * 4)
    episode = Episode(
        support_idx=np.array([0, 1, 4, 5, 8, 9]),
        support_y=np.array([0, 0, 1, 1, 2, 2]),
        query_idx=np.array([2, 3, 6, 7, 10, 11]),
        query_y=np.array([0, 0, 1, 1, 2, 2]),
    )
    acc = episode_accuracy(
        _Identity(), episode, images, personalize_steps=0, embed_dim=3
    )
    assert acc == 1.0


def test_episode_accuracy_personalization_runs_and_is_bounded():
    e1, e2 = np.eye(2, dtype=np.float32)
    images = np.stack([e1] * 4 + [e2] * 4)
    episode = Episode(
        support_idx=np.array([0, 1, 4, 5]),
        support_y=np.array([0, 0, 1, 1]),
        query_idx=np.array([2, 3, 6, 7]),
        query_y=np.array([0, 0, 1, 1]),
    )
    acc = episode_accuracy(
        _Identity(),
        episode,
        images,
        personalize_steps=3,
        personalize_lr=0.5,
        embed_dim=2,
    )
    assert 0.0 <= acc <= 1.0


def test_episode_accuracy_rejects_negative_personalize_steps():
    episode = Episode(
        support_idx=np.array([0]),
        support_y=np.array([0]),
        query_idx=np.array([1]),
        query_y=np.array([0]),
    )
    with pytest.raises(ValueError):
        episode_accuracy(_Identity(), episode, np.zeros((2, 3)), personalize_steps=-1)


def test_evaluate_tasks_returns_nan_on_infeasible_pool():
    labels = np.repeat(np.arange(10), 20)
    sampler = EpisodeSampler(labels, n_way=5, k_shot=2, q_query=2)
    acc = evaluate_tasks(
        _Identity(),
        sampler,
        np.zeros((200, 3), dtype=np.float32),
        n_episodes=2,
        rng=np.random.default_rng(0),
        restrict_classes=[0, 1],  # 2 classes < n_way -> skipped, not raised
        n_way=5,
    )
    assert np.isnan(acc)
