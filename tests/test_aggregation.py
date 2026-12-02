"""Unit tests: FedAvg equals the sample-weighted mean; Reptile interpolation;
participation scheduling."""

import numpy as np
import pytest
import torch

from fedepisodes.server import (
    FedAvgAggregator,
    ReptileAggregator,
    make_aggregator,
    sample_participants,
)


def test_fedavg_is_sample_weighted_mean():
    sd1 = {"w": torch.tensor([1.0, 2.0]), "b": torch.tensor([0.0])}
    sd2 = {"w": torch.tensor([3.0, 6.0]), "b": torch.tensor([4.0])}
    template = {"w": torch.zeros(2), "b": torch.zeros(1)}
    out = FedAvgAggregator().aggregate([(sd1, 1), (sd2, 3)], template)
    # (1*1 + 3*3) / 4 = 2.5 ; (1*2 + 3*6) / 4 = 5.0 ; (0 + 3*4)/4 = 3.0
    assert torch.allclose(out["w"], torch.tensor([2.5, 5.0]))
    assert torch.allclose(out["b"], torch.tensor([3.0]))


def test_fedavg_preserves_integer_buffer_dtype():
    sd1 = {"n": torch.tensor(2, dtype=torch.int64)}
    sd2 = {"n": torch.tensor(6, dtype=torch.int64)}
    template = {"n": torch.zeros((), dtype=torch.int64)}
    out = FedAvgAggregator().aggregate([(sd1, 1), (sd2, 1)], template)
    assert out["n"].dtype == torch.int64
    assert int(out["n"].item()) == 4


def test_reptile_interpolates_toward_client_mean():
    client = {"w": torch.tensor([4.0])}
    template = {"w": torch.tensor([0.0])}
    out = ReptileAggregator(beta=0.25).aggregate([(client, 1)], template)
    assert torch.allclose(out["w"], torch.tensor([1.0]))


def test_reptile_rejects_bad_beta():
    with pytest.raises(ValueError):
        ReptileAggregator(beta=0.0)
    with pytest.raises(ValueError):
        ReptileAggregator(beta=1.5)


def test_make_aggregator_dispatch():
    from fedepisodes.server import FedProxAggregator

    assert isinstance(make_aggregator("fedavg"), FedAvgAggregator)
    assert isinstance(make_aggregator("fedprox"), FedProxAggregator)
    assert isinstance(make_aggregator("reptile", reptile_beta=0.2), ReptileAggregator)
    with pytest.raises(ValueError):
        make_aggregator("local")  # 'local' needs no aggregator


def test_participants_size_uniqueness_and_determinism():
    rng = np.random.default_rng(0)
    p = sample_participants(20, 0.1, rng)
    assert len(p) == 2
    assert len(set(p)) == 2
    assert p == sorted(p)
    # fraction 1.0 selects everyone
    assert sample_participants(7, 1.0, np.random.default_rng(1)) == list(range(7))
    # determinism under identical seeds
    a = sample_participants(50, 0.2, np.random.default_rng(42))
    b = sample_participants(50, 0.2, np.random.default_rng(42))
    assert a == b


def test_participants_rejects_invalid_fraction():
    with pytest.raises(ValueError):
        sample_participants(10, 0.0, np.random.default_rng(0))
    with pytest.raises(ValueError):
        sample_participants(10, 1.5, np.random.default_rng(0))
