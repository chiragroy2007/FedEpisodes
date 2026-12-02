"""End-to-end CPU smoke tests: tiny federated runs complete and export,
including the extreme-label-skew arm of the benchmark matrix."""

import json

import numpy as np
import pytest

from fedepisodes.report import (
    RunConfig,
    export_csv,
    export_json,
    load_config,
    render_markdown,
    run,
)


def _tiny_config(**overrides) -> RunConfig:
    base = dict(
        dataset="synthetic",
        synthetic_n_classes=20,
        synthetic_per_class=30,
        synthetic_image_size=32,
        n_clients=3,
        partition="dirichlet",
        dirichlet_alpha=1.0,
        n_tasks=2,
        n_rounds=2,
        strategy="fedavg",
        participation_fraction=1.0,
        local_epochs=1,
        batch_size=16,
        lr=0.01,
        loss="contrastive",
        ssl=False,
        embed_dim=32,
        n_way=5,
        k_shot=2,
        q_query=2,
        eval_episodes=2,
        personalize_steps=0,
        seed=0,
        device="cpu",
    )
    base.update(overrides)
    return RunConfig(**base)


def test_fedavg_run_end_to_end(tmp_path):
    result = run(_tiny_config(output_dir=str(tmp_path)))
    assert result.acc_matrix.shape[0] == 2
    assert result.acc_matrix.shape[1] >= 1
    assert 0.0 <= result.final_acc <= 1.0
    assert result.total_uploaded_bytes > 0
    assert result.total_downloaded_bytes > 0
    assert len(result.rounds) == 2
    for rec in result.rounds:
        assert rec.participants == [0, 1, 2]
        assert 0.0 <= rec.mean_acc <= 1.0
    # per-client transfer metrics are finite for this fully-defined run
    assert np.isfinite(result.bwt) and np.isfinite(result.fwt)
    assert len(result.client_bwt) == 3 and len(result.client_fwt) == 3


def test_extreme_label_skew_arm_runs(tmp_path):
    """The alpha=0.05 arm of the benchmark matrix must execute end-to-end.

    Adaptive task streams and per-task episode widths make extreme skew
    runnable; client-task evaluations that cannot form >=2-way episodes are
    skipped and counted rather than aborting the run.
    """
    result = run(
        _tiny_config(
            n_clients=20,
            dirichlet_alpha=0.05,
            participation_fraction=0.2,
            n_tasks=4,
            synthetic_n_classes=64,
            synthetic_per_class=20,
            eval_episodes=2,
            output_dir=str(tmp_path),
        )
    )
    assert np.isfinite(result.final_acc)
    assert 0.0 <= result.final_acc <= 1.0
    assert result.skipped_evals >= 0  # reported, not hidden
    assert np.isfinite(result.bwt)


def test_reptile_ssl_personalization_run(tmp_path):
    result = run(
        _tiny_config(
            strategy="reptile",
            reptile_beta=0.3,
            loss="ntxent",
            ssl=True,
            personalize_steps=2,
            personalize_lr=0.05,
            output_dir=str(tmp_path),
        )
    )
    assert 0.0 <= result.final_acc <= 1.0
    assert np.isfinite(result.bwt)


def test_local_strategy_is_zero_communication(tmp_path):
    result = run(_tiny_config(strategy="local", output_dir=str(tmp_path)))
    assert 0.0 <= result.final_acc <= 1.0
    # no server -> no bytes move; the no-federation lower bound is zero-cost
    assert result.total_uploaded_bytes == 0
    assert result.total_downloaded_bytes == 0
    for rec in result.rounds:
        assert rec.uploaded_bytes == 0
        assert rec.downloaded_bytes == 0


def test_pml_loss_and_miner_run(tmp_path):
    pytest.importorskip("pytorch_metric_learning")
    result = run(
        _tiny_config(
            loss="pml:TripletMarginLoss",
            miner="pml:MultiSimilarityMiner",
            output_dir=str(tmp_path),
        )
    )
    assert np.isfinite(result.final_acc)


def test_exports_write_valid_files(tmp_path):
    result = run(_tiny_config(output_dir=str(tmp_path)))
    json_path = tmp_path / "results.json"
    csv_path = tmp_path / "rounds.csv"
    export_json(result, str(json_path))
    export_csv(result, str(csv_path))
    payload = json.loads(json_path.read_text())
    assert payload["summary"]["strategy"] == "fedavg"
    assert "skipped_evals" in payload["summary"]
    assert len(payload["rounds"]) == 2
    assert payload["client_transfer"]["bwt"] == result.client_bwt
    assert set(payload["client_arrival_rounds"]) == {"0", "1", "2"}
    assert "acc_task_0" in csv_path.read_text()
    table = render_markdown(result)
    assert "BWT" in table and "uploaded" in table and "skipped" in table


def test_config_yaml_roundtrip_and_validation(tmp_path):
    import yaml

    config = _tiny_config()
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config.to_dict()))
    loaded = load_config(str(path))
    assert loaded.seed == config.seed
    bad = tmp_path / "bad.yaml"
    bad.write_text("not_a_key: 1")
    try:
        load_config(str(bad))
        raise AssertionError("expected ValueError for unknown key")
    except ValueError as exc:
        assert "not_a_key" in str(exc)


def test_invalid_configs_raise_actionable_errors():
    for overrides, fragment in [
        (dict(strategy="bogus"), "strategy"),
        (dict(participation_fraction=0.0), "participation"),
        (dict(ssl=True, loss="contrastive"), "ssl"),
        (dict(miner="pml:MultiSimilarityMiner"), "miner"),
        # 50 clients cannot be guaranteed even one example each from only 4
        (dict(n_clients=50, synthetic_n_classes=2, synthetic_per_class=2),
         "min_size"),
    ]:
        try:
            run(_tiny_config(**overrides))
            raise AssertionError(f"expected ValueError for {overrides}")
        except ValueError as exc:
            assert fragment in str(exc).lower()
