"""Offline tests for the classification runner."""

import logging
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import torch
from torchgeo.datasets import DatasetNotFoundError

from geo_eval_harness.config.presets import resolve_run_config
from geo_eval_harness.config.run import RunConfig, validate_run_config
from geo_eval_harness.few_shot import few_shot_indices
from geo_eval_harness.main import (
    LinearProbeDivergedError,
    evaluate_few_shot_episode,
    evaluate_logistic,
    fit_and_score_logistic,
    main,
    select_logistic_c,
)
from geo_eval_harness.resume import few_shot_config_hash, resample_config_hash
from tests.support.runner import (
    RunnerMocks,
    _chainable_model_mock,
    _compose_cfg,
    _hash_for,
    _resume_row,
    _synthetic_embeddings,
    _synthetic_loaders,
)
from tests.support.runner import runner as runner

KNN_ONLY = {"methods": ["knn"]}
FEW_SHOT = {"methods": ["few_shot"], "few_shot": {"shots": [1, 2], "episodes": 2}}
RESAMPLE = {"methods": ["resample"], "resample": {"seeds": [0, 1, 2]}}


class TestClassificationRun:
    def test_dataset_override_routes_recipe_and_changes_resume_key(
        self, tmp_path: Path, runner: RunnerMocks
    ) -> None:
        out = tmp_path / "out.csv"
        cfg = _compose_cfg(
            out,
            overrides={
                "classification": KNN_ONLY,
                "model": {
                    "name": "torchgeo/scalemae_large_fmow",
                    "kwargs": {"res": 3.5, "pool": "cls"},
                },
                "input": {"image_size": 64, "interpolation": "area"},
            },
        )

        main(cfg)

        assert runner.data.call_args.kwargs["image_size"] == 64
        assert runner.data.call_args.kwargs["interpolation"] == "area"
        instantiated_cfg = runner.build.call_args.args[0]
        assert instantiated_cfg.kwargs["res"] == 3.5
        assert instantiated_cfg.kwargs["pool"] == "cls"
        assert "interpolation" not in instantiated_cfg.kwargs
        assert "image_size" not in instantiated_cfg.kwargs

        first_row = pd.read_csv(out).iloc[0]
        assert first_row["res"] == 3.5
        assert first_row["pool"] == "cls"

        changed_cfg = cfg.model_copy(deep=True)
        changed_cfg.output.resume = True
        changed_cfg.model.kwargs["pool"] = "mean"
        runner.knn.reset_mock()
        main(changed_cfg)

        runner.knn.assert_called_once()
        rows = pd.read_csv(out)
        assert set(rows["pool"]) == {"cls", "mean"}

    @pytest.mark.parametrize("normalization", ["bandspec_zscore", "model_native"])
    def test_knn_row_preserves_metrics_and_metadata(
        self, tmp_path: Path, runner: RunnerMocks, normalization: str
    ) -> None:
        out = tmp_path / "out.csv"
        cfg = _compose_cfg(out, overrides={"classification": KNN_ONLY})
        runner.build.return_value.effective_normalization = normalization

        main(cfg)

        df = pd.read_csv(out)
        assert list(df["method"]) == ["knn5"]
        row = df.iloc[0]
        assert row["metric_name"] == "accuracy"
        assert row["dataset"] == "m-eurosat"
        assert (row["metric_value"], row["ci_lower"], row["ci_upper"]) == (0.5, 0.45, 0.55)
        assert row["ece"] == 0.05
        resolved, preset = resolve_run_config(cfg, "m-eurosat")
        assert row["model"] == preset.target
        assert row["name"] == preset.name
        assert row["num_classes"] == 10
        assert row["partition"] == resolved.input.partition
        assert row["bands"] == resolved.input.bands
        assert row["normalization"] == normalization
        assert row["config_hash"] == _hash_for(cfg)

    @pytest.mark.parametrize(
        ("error", "strict", "raises"),
        [
            (RuntimeError("linear probe failed"), False, True),
            (RuntimeError("linear probe failed"), True, True),
            (LinearProbeDivergedError("linear probe failed"), False, False),
            (LinearProbeDivergedError("linear probe failed"), True, True),
        ],
    )
    @pytest.mark.usefixtures("runner")
    def test_completed_knn_survives_later_linear_failure(
        self, tmp_path: Path, *, error: RuntimeError, strict: bool, raises: bool
    ) -> None:
        out = tmp_path / "out.csv"
        cfg = _compose_cfg(out)
        outcome = (
            pytest.raises(RuntimeError, match="linear probe failed") if raises else nullcontext()
        )

        with mock.patch("geo_eval_harness.main.evaluate_logistic", side_effect=error), outcome:
            main(cfg, strict=strict)

        df = pd.read_csv(out)
        assert list(df["method"]) == ["knn5"]
        row = df.iloc[0]
        assert (row["metric_value"], row["ci_lower"], row["ci_upper"]) == (0.5, 0.45, 0.55)
        assert row["ece"] == 0.05
        assert row["config_hash"] == _hash_for(cfg)

    @pytest.mark.parametrize(
        "error", [FileNotFoundError("missing dataset"), DatasetNotFoundError("missing")]
    )
    def test_missing_dataset_raises(
        self, tmp_path: Path, runner: RunnerMocks, error: Exception
    ) -> None:
        out = tmp_path / "out.csv"
        cfg = _compose_cfg(out)
        runner.data.side_effect = error

        with pytest.raises(type(error)) as exc_info:
            main(cfg)
        assert exc_info.value is error
        assert not out.exists()

    def test_unknown_dataset_raises(self, tmp_path: Path) -> None:
        cfg = _compose_cfg(tmp_path / "out.csv", overrides={"datasets": ["unknown-dataset"]})
        with pytest.raises(KeyError, match="unknown-dataset"):
            main(cfg)


@pytest.mark.parametrize(
    ("requested", "expected_device", "precision"),
    [
        ("cuda", "cuda:1", "high"),
        ("auto", "cuda:1", "highest"),
    ],
)
def test_device_resolution_and_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requested: str,
    expected_device: str,
    precision: str,
) -> None:
    cfg = validate_run_config(
        {
            "model": {"name": "rcf"},
            "datasets": ["m-eurosat"],
            "runtime": {"device": requested, "matmul_precision": precision},
            "classification": {"methods": ["knn"]},
            "output": {"file": str(tmp_path / "out.csv")},
        }
    )
    original = cfg.model_dump_json()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    set_precision = mock.Mock()
    monkeypatch.setattr(torch, "set_float32_matmul_precision", set_precision)
    with (
        mock.patch("geo_eval_harness.main.get_datasets", return_value=_synthetic_loaders()) as data,
        mock.patch(
            "geo_eval_harness.main.build_model", return_value=_chainable_model_mock()
        ) as build,
        mock.patch(
            "geo_eval_harness.main.embed_split", side_effect=_synthetic_embeddings()
        ) as embed,
        mock.patch(
            "geo_eval_harness.main.evaluate_knn",
            return_value=(0.5, 0.45, 0.55, {"ece": 0.05, "rms_ce": 0.07, "mce": 0.1}, 6),
        ),
    ):
        main(cfg)
        set_precision.assert_called_once_with(precision)
        assert cfg.model_dump_json() == original
        assert build.return_value.to.call_args.args[0] == torch.device(expected_device)
        assert all(call.args[2] == torch.device(expected_device) for call in embed.call_args_list)
        output = Path(cfg.output.file)
        before = output.read_bytes()
        data.reset_mock()
        build.reset_mock()
        cfg.output.resume = True
        main(cfg)
    data.assert_not_called()
    build.assert_not_called()
    assert output.read_bytes() == before


class TestDeviceResolution:
    @pytest.mark.parametrize(
        ("device", "expected"), [("cuda:0", "cuda:0"), ("mps", "mps:0"), ("auto", "mps:0")]
    )
    def test_implicit_knn_device_follows_model_device(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        runner: RunnerMocks,
        device: str,
        expected: str,
    ) -> None:
        cfg = _compose_cfg(
            tmp_path / "out.csv",
            overrides={
                "runtime": {"device": device},
                "classification": KNN_ONLY | {"knn_device": None},
            },
        )
        monkeypatch.setattr(torch.cuda, "is_available", lambda: expected.startswith("cuda"))
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

        main(cfg)

        assert runner.knn.call_args.kwargs["device"] == expected

    @pytest.mark.parametrize(
        ("device", "available", "message"),
        [
            ("cuda", False, "CUDA is unavailable"),
            ("cuda:2", True, "CUDA index 2"),
        ],
    )
    def test_direct_main_rejects_invalid_cuda_before_loading(
        self, tmp_path: Path, runner: RunnerMocks, device: str, *, available: bool, message: str
    ) -> None:
        cfg = _compose_cfg(tmp_path / "out.csv", overrides={"runtime": {"device": device}})

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=available),
            mock.patch.object(torch.cuda, "device_count", return_value=2),
            pytest.raises(ValueError, match=message),
        ):
            main(cfg)

        runner.data.assert_not_called()
        runner.build.assert_not_called()
        assert not (tmp_path / "out.csv").exists()

    def test_auto_cpu_resumes_existing_cpu_results(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner: RunnerMocks
    ) -> None:
        output = tmp_path / "out.csv"
        cfg = _compose_cfg(output, overrides={"classification": KNN_ONLY})
        pd.DataFrame([_resume_row(cfg, method="knn5", metric_name="accuracy")]).to_csv(
            output, index=False
        )
        before = output.read_bytes()
        cfg.runtime.device = "auto"
        cfg.output.resume = True
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

        main(cfg)

        runner.data.assert_not_called()
        runner.build.assert_not_called()
        assert output.read_bytes() == before
        assert cfg.runtime.device == "auto"


class TestResume:
    def test_resume_complete_preflight_skips_data_loading_and_model_init(
        self, tmp_path: Path, runner: RunnerMocks
    ) -> None:
        out = tmp_path / "out.csv"
        cfg = _compose_cfg(out, overrides={"output": {"resume": True}})
        pd.DataFrame(
            [
                _resume_row(cfg, method="knn5", metric_name="accuracy"),
                _resume_row(cfg, method="linear", metric_name="accuracy"),
            ]
        ).to_csv(out, index=False)

        main(cfg)

        runner.data.assert_not_called()
        runner.build.assert_not_called()
        assert len(pd.read_csv(out)) == 2

    def test_non_resume_still_runs_even_with_matching_existing_rows(
        self, tmp_path: Path, runner: RunnerMocks
    ) -> None:
        out = tmp_path / "out.csv"
        cfg = _compose_cfg(out, overrides={"classification": KNN_ONLY})
        pd.DataFrame([_resume_row(cfg, method="knn5", metric_name="accuracy")]).to_csv(
            out, index=False
        )

        main(cfg)

        runner.data.assert_called_once()
        runner.build.assert_called_once()
        runner.knn.assert_called_once()
        assert int((pd.read_csv(out)["method"] == "knn5").sum()) == 2

    def test_model_eval_overrides_do_not_change_classification_resume_semantics(
        self, tmp_path: Path, runner: RunnerMocks
    ) -> None:
        out = tmp_path / "out.csv"
        cfg = _compose_cfg(
            out,
            overrides={
                "output": {"resume": True},
                "model": {"name": "olmoearth_v1_2_base"},
                "classification": {
                    "knn_device": "cpu",
                    "knn_k": 7,
                    "linear": {
                        "refit_train_val": False,
                        "c_log10_start": -5.0,
                        "c_log10_stop": -4.0,
                    },
                    "calibration": {"n_bins_linear": 15},
                },
            },
        )
        method = "knn7"
        pd.DataFrame([_resume_row(cfg, method=method, metric_name="accuracy")]).to_csv(
            out, index=False
        )

        with mock.patch(
            "geo_eval_harness.main.evaluate_logistic",
            return_value=(
                0.6,
                0.52,
                0.66,
                0.1,
                {"ece": 0.04, "rms_ce": 0.06, "mce": 0.09},
                {"ece_ts": 0.04, "rms_ce_ts": 0.06, "mce_ts": 0.09, "temperature": 0.8},
            ),
        ) as linear_mock:
            main(cfg)

        runner.data.assert_called_once()
        runner.build.assert_called_once()
        runner.knn.assert_not_called()
        linear_mock.assert_called_once()

        linear_call = linear_mock.call_args
        expected_start = cfg.classification.linear.c_log10_start
        expected_stop = cfg.classification.linear.c_log10_stop
        assert linear_call.args[1] == pytest.approx([10**expected_start, 10**expected_stop])
        evaluation_cfg = linear_call.args[2].classification
        assert evaluation_cfg.bootstrap_samples == cfg.classification.bootstrap_samples
        assert evaluation_cfg.linear.refit_train_val is cfg.classification.linear.refit_train_val
        assert (
            evaluation_cfg.calibration.n_bins_linear == cfg.classification.calibration.n_bins_linear
        )

        df = pd.read_csv(out)
        linear_row = df[df["method"] == "linear"].iloc[0]
        assert linear_row["bootstrap"] == cfg.classification.bootstrap_samples
        assert bool(linear_row["merge_val"]) is cfg.classification.linear.refit_train_val
        assert int((df["method"] == "linear").sum()) == 1
        assert int((df["method"] == method).sum()) == 1
        assert linear_row["c_range_start"] == expected_start
        assert linear_row["c_range_stop"] == expected_stop

    def test_resume_reruns_when_evaluation_config_changes(
        self, tmp_path: Path, runner: RunnerMocks
    ) -> None:
        """A stale row must not suppress a run with a different random seed."""
        out = tmp_path / "out.csv"
        old_cfg = _compose_cfg(out, overrides={"classification": KNN_ONLY})
        cfg = _compose_cfg(
            out,
            overrides={
                "output": {"resume": True},
                "runtime": {"seed": 7},
                "classification": KNN_ONLY,
            },
        )
        pd.DataFrame([_resume_row(old_cfg, method="knn5", metric_name="accuracy")]).to_csv(
            out, index=False
        )

        main(cfg)

        runner.knn.assert_called_once()

    def test_feature_standardize_scales_probe_features_and_has_its_own_resume_key(
        self, tmp_path: Path, runner: RunnerMocks
    ) -> None:
        out = tmp_path / "out.csv"
        raw_cfg = _compose_cfg(out, overrides={"classification": KNN_ONLY})
        cfg = _compose_cfg(
            out,
            overrides={
                "output": {"resume": True},
                "classification": KNN_ONLY | {"feature_standardize": True},
            },
        )
        pd.DataFrame([_resume_row(raw_cfg, method="knn5", metric_name="accuracy")]).to_csv(
            out, index=False
        )

        main(cfg)
        train, test = runner.knn.call_args.args[:2]
        runner.knn.reset_mock()
        main(cfg)

        runner.knn.assert_not_called()
        raw_train, _, raw_test = _synthetic_embeddings()
        mean, std = raw_train[0].mean(axis=0), raw_train[0].std(axis=0)
        assert train.features.mean(axis=0) == pytest.approx(0, abs=1e-5)
        assert train.features.std(axis=0) == pytest.approx(1, abs=1e-4)
        assert test.features == pytest.approx((raw_test[0] - mean) / std, abs=1e-4)
        assert list(pd.read_csv(out)["method"]) == ["knn5", "knn5-std"]


def _few_shot_hash(cfg: RunConfig) -> str:
    resolved, preset = resolve_run_config(cfg, cfg.datasets[0])
    return few_shot_config_hash(resolved, preset, task="classification")


def test_few_shot_episodes_skip_the_validation_split_and_resume_one_at_a_time(
    tmp_path: Path, runner: RunnerMocks, caplog: pytest.LogCaptureFixture
) -> None:
    out = tmp_path / "out.csv"
    with_linear = {
        **FEW_SHOT,
        "methods": ["linear", "few_shot"],
        "linear": {"refit_train_val": False},
        "calibration": {"temp_scale": True},
    }
    cfg = _compose_cfg(out, overrides={"classification": with_linear})

    with (
        mock.patch("geo_eval_harness.main.select_logistic_c", wraps=select_logistic_c) as sweep,
        caplog.at_level(logging.WARNING),
    ):
        main(cfg)

    # Only the full linear probe sweeps C on the validation split.
    sweep.assert_called_once()
    assert runner.data.call_args.kwargs["shuffle_train"] is False
    # Classes 6-9 have one training example each, so the 2-shot episodes are skipped.
    assert sum("skipping 2-shot episodes" in r.getMessage() for r in caplog.records) == 1
    rows = pd.read_csv(out)
    episodes = rows[rows["method"] == "linear-fewshot"]
    columns = ["shots", "episode_seed", "n_train", "n_val", "merge_val", "best_c"]
    assert episodes[columns].to_numpy().tolist() == [
        [1, 0, 10, 0, False, 1.0],
        [1, 1, 10, 0, False, 1.0],
    ]
    assert episodes["temperature"].isna().all()
    assert set(episodes["config_hash"]) == {_few_shot_hash(cfg)}

    episodes.iloc[[0]].to_csv(out, index=False)
    resumed = _compose_cfg(out, overrides={"classification": FEW_SHOT, "output": {"resume": True}})
    with mock.patch(
        "geo_eval_harness.main.evaluate_few_shot_episode", wraps=evaluate_few_shot_episode
    ) as episode:
        main(resumed)

    episode.assert_called_once()
    assert pd.read_csv(out)["episode_seed"].tolist() == [0, 1]


def test_few_shot_only_runs_embed_the_episode_samples_and_match_full_runs(
    tmp_path: Path, runner: RunnerMocks
) -> None:
    full, only = tmp_path / "full.csv", tmp_path / "only.csv"
    with_knn = {**FEW_SHOT, "methods": ["knn", "few_shot"]}
    main(_compose_cfg(full, overrides={"classification": with_knn}))
    runner.embed.reset_mock()

    main(_compose_cfg(only, overrides={"classification": FEW_SHOT}))

    assert [call.kwargs["split"] for call in runner.embed.call_args_list] == ["train", "test"]
    labels = np.arange(16) % 10
    drawn = [few_shot_indices(labels, 1, seed, num_classes=10) for seed in (0, 1)]
    subset = runner.embed.call_args_list[0].args[1].dataset
    assert subset.indices == np.unique(np.concatenate(drawn)).tolist()
    only_rows = pd.read_csv(only)
    full_rows = pd.read_csv(full).query("method == 'linear-fewshot'").reset_index(drop=True)
    pd.testing.assert_frame_equal(only_rows, full_rows[only_rows.columns], check_dtype=False)


def test_few_shot_only_edge_cases(tmp_path: Path, runner: RunnerMocks) -> None:
    # No valid shots -> nothing is embedded.
    too_large = {"methods": ["few_shot"], "few_shot": {"shots": [5], "episodes": 1}}
    main(_compose_cfg(tmp_path / "empty.csv", overrides={"classification": too_large}))
    runner.embed.assert_not_called()

    # Datasets without split_labels fall back to embedding all three splits.
    with mock.patch("geo_eval_harness.datasets.m_eurosat.MEurosat.split_labels", return_value=None):
        main(_compose_cfg(tmp_path / "fallback.csv", overrides={"classification": FEW_SHOT}))
    assert [call.kwargs["split"] for call in runner.embed.call_args_list] == [
        "train",
        "val",
        "test",
    ]

    # Disagreement between split_labels and the loaded training labels fails loudly.
    wrong = (np.arange(16) + 1) % 10
    with (
        mock.patch("geo_eval_harness.datasets.m_eurosat.MEurosat.split_labels", return_value=wrong),
        pytest.raises(ValueError, match="split_labels disagrees"),
    ):
        main(_compose_cfg(tmp_path / "mismatch.csv", overrides={"classification": FEW_SHOT}))


def test_few_shot_episodes_standardize_with_their_own_training_statistics(
    tmp_path: Path, runner: RunnerMocks
) -> None:
    out = tmp_path / "out.csv"
    classification = {
        "methods": ["few_shot"],
        "few_shot": {"shots": [1], "episodes": 1},
        "feature_standardize": True,
    }

    with mock.patch(
        "geo_eval_harness.main.fit_and_score_logistic", wraps=fit_and_score_logistic
    ) as fit:
        main(_compose_cfg(out, overrides={"classification": classification}))

    train = fit.call_args.args[0]
    assert train.features.mean(dim=0).numpy() == pytest.approx(0, abs=1e-5)
    assert list(pd.read_csv(out)["method"]) == ["linear-fewshot-std"]


@pytest.mark.parametrize("strict", [False, True])
def test_few_shot_divergence_skips_one_episode_unless_strict(
    tmp_path: Path, runner: RunnerMocks, *, strict: bool
) -> None:
    out = tmp_path / "out.csv"
    classification = {"methods": ["few_shot"], "few_shot": {"shots": [1], "episodes": 2}}
    cfg = _compose_cfg(out, overrides={"classification": classification})
    diverges = iter([True, False])

    def first_episode_diverges(*args: object, **kwargs: object) -> object:
        if next(diverges):
            raise LinearProbeDivergedError("no usable C")
        return evaluate_few_shot_episode(*args, **kwargs)

    with mock.patch(
        "geo_eval_harness.main.evaluate_few_shot_episode", side_effect=first_episode_diverges
    ):
        if strict:
            with pytest.raises(LinearProbeDivergedError):
                main(cfg, strict=True)
            return
        main(cfg)

    assert pd.read_csv(out)["episode_seed"].tolist() == [1]


def _resample_hash(cfg: RunConfig) -> str:
    resolved, preset = resolve_run_config(cfg, cfg.datasets[0])
    return resample_config_hash(resolved, preset, task="classification")


def _fit_scoring(accuracy: float) -> tuple[object, ...]:
    """Return what ``evaluate_logistic`` returns for a probe with test ``accuracy``."""
    calibration = {"ece": 0.1, "rms_ce": 0.2, "mce": 0.3}
    no_scaling = {"ece_ts": None, "rms_ce_ts": None, "mce_ts": None, "temperature": None}
    return accuracy, 0.0, 1.0, 0.01, calibration, no_scaling


def test_resample_seeds_refit_on_stratified_resamples_and_summarize_the_spread(
    tmp_path: Path, runner: RunnerMocks
) -> None:
    out = tmp_path / "out.csv"
    cfg = _compose_cfg(out, overrides={"classification": RESAMPLE})
    fit = mock.Mock(side_effect=[_fit_scoring(score) for score in (0.5, 0.7, 0.9)])

    with mock.patch("geo_eval_harness.main.evaluate_logistic", fit):
        main(cfg)

    (train_features, train_labels), (val_features, _), _ = _synthetic_embeddings()
    resamples = [call.args[0] for call in fit.call_args_list]
    for splits in resamples:
        assert np.bincount(splits.train.labels).tolist() == np.bincount(train_labels).tolist()
        assert set(map(bytes, splits.train.features)) <= set(map(bytes, train_features))
        np.testing.assert_array_equal(splits.val.features, val_features)
    assert not np.array_equal(resamples[0].train.features, resamples[1].train.features)
    rows = pd.read_csv(out, dtype={"config_hash": str})
    assert rows["metric_name"].tolist() == [*["accuracy"] * 3, "accuracy_mean", "accuracy_std"]
    assert rows["metric_value"].tolist() == pytest.approx([0.5, 0.7, 0.9, 0.7, 0.2])
    assert rows["resample_seed"].tolist()[:3] == [0, 1, 2]
    assert rows["resample_seed"].iloc[3:].isna().all()
    assert set(rows["method"]) == {"linear-resample"}
    assert set(rows["config_hash"]) == {_resample_hash(cfg)}


def test_resample_resumes_as_a_whole_and_reproduces_a_seed_when_the_seeds_change(
    tmp_path: Path, runner: RunnerMocks
) -> None:
    out = tmp_path / "out.csv"
    resumed = {"classification": RESAMPLE, "output": {"resume": True}}
    main(_compose_cfg(out, overrides=resumed))

    with mock.patch("geo_eval_harness.main.evaluate_logistic") as fit:
        main(_compose_cfg(out, overrides=resumed))
    fit.assert_not_called()

    reseeded = {**RESAMPLE, "resample": {"seeds": [0, 1]}}
    main(_compose_cfg(out, overrides={"classification": reseeded, "output": {"resume": True}}))
    rows = pd.read_csv(out)
    summaries = ["accuracy_mean", "accuracy_std"]
    assert rows["metric_name"].tolist()[5:] == ["accuracy", "accuracy", *summaries]
    assert rows["metric_value"].iloc[5] == pytest.approx(rows["metric_value"].iloc[0])


def test_resample_standardizes_each_resample_with_its_own_statistics(
    tmp_path: Path, runner: RunnerMocks
) -> None:
    out = tmp_path / "out.csv"
    classification = {**RESAMPLE, "feature_standardize": True}

    with mock.patch("geo_eval_harness.main.evaluate_logistic", wraps=evaluate_logistic) as fit:
        main(_compose_cfg(out, overrides={"classification": classification}))

    for call in fit.call_args_list:
        assert call.args[0].train.features.mean(axis=0) == pytest.approx(0, abs=1e-5)
    assert set(pd.read_csv(out)["method"]) == {"linear-resample-std"}


@pytest.mark.parametrize("strict", [False, True])
def test_resample_divergence_drops_every_seed_with_one_warning_unless_strict(
    tmp_path: Path, runner: RunnerMocks, caplog: pytest.LogCaptureFixture, *, strict: bool
) -> None:
    out = tmp_path / "out.csv"
    classification = {**RESAMPLE, "methods": ["knn", "resample"]}
    cfg = _compose_cfg(out, overrides={"classification": classification})
    fit = mock.Mock(side_effect=[_fit_scoring(0.5), LinearProbeDivergedError("no usable C")])

    with (
        mock.patch("geo_eval_harness.main.evaluate_logistic", fit),
        caplog.at_level(logging.WARNING),
    ):
        if strict:
            with pytest.raises(LinearProbeDivergedError):
                main(cfg, strict=True)
            return
        main(cfg)

    assert fit.call_count == 2
    assert sum(r.getMessage().startswith("[resample]") for r in caplog.records) == 1
    assert pd.read_csv(out)["method"].tolist() == ["knn5"]


def test_pending_resample_keeps_few_shot_runs_from_embedding_only_episode_samples(
    tmp_path: Path, runner: RunnerMocks
) -> None:
    out = tmp_path / "out.csv"
    classification = {
        **RESAMPLE,
        "methods": ["few_shot", "resample"],
        "few_shot": {"shots": [1], "episodes": 1},
    }

    main(_compose_cfg(out, overrides={"classification": classification}))

    assert [call.kwargs["split"] for call in runner.embed.call_args_list] == [
        "train",
        "val",
        "test",
    ]
    assert set(pd.read_csv(out)["method"]) == {"linear-fewshot", "linear-resample"}
