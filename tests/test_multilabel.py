"""Tests for multi-label support and KNNClassifier."""

import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score
from sklearn.neighbors import NearestNeighbors

import geo_eval_harness.knn as knn
from geo_eval_harness.config.run import RunConfig
from geo_eval_harness.knn import KNNClassifier
from geo_eval_harness.results import classification_scores
from geo_eval_harness.utils import FeatureSplit, FeatureSplits
from tests.support.numerical import isolated_torch_rng as isolated_torch_rng

pytestmark = pytest.mark.usefixtures("isolated_torch_rng")

_cuda_available = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


@pytest.fixture
def multilabel_data():
    rng = np.random.default_rng(42)
    n_train, n_val, n_test = 200, 50, 50
    n_features, n_classes = 32, 10
    n_total = n_train + n_val + n_test

    X = rng.standard_normal((n_total, n_features)).astype(np.float32)
    # About three positive labels per sample, with at least one on every sample.
    Y = (rng.random((n_total, n_classes)) > 0.7).astype(np.float32)
    for i in range(n_total):
        if Y[i].sum() == 0:
            Y[i, rng.integers(0, n_classes)] = 1.0

    return {
        "x_train": X[:n_train],
        "y_train": Y[:n_train],
        "x_val": X[n_train : n_train + n_val],
        "y_val": Y[n_train : n_train + n_val],
        "x_test": X[n_train + n_val :],
        "y_test": Y[n_train + n_val :],
        "n_classes": n_classes,
    }


@pytest.fixture
def singlelabel_data():
    rng = np.random.default_rng(99)
    n_train, n_test = 100, 30
    n_features, n_classes = 16, 4

    X_train = rng.standard_normal((n_train, n_features)).astype(np.float32)
    y_train = rng.integers(0, n_classes, size=n_train).astype(np.int64)
    X_test = rng.standard_normal((n_test, n_features)).astype(np.float32)
    y_test = rng.integers(0, n_classes, size=n_test).astype(np.int64)

    return {
        "x_train": X_train,
        "y_train": y_train,
        "x_test": X_test,
        "y_test": y_test,
        "n_classes": n_classes,
    }


@pytest.mark.parametrize("multi_label", [False, True])
def test_knn_votes_follow_euclidean_neighbors(*, multi_label: bool) -> None:
    rng = np.random.default_rng(0)
    train = rng.standard_normal((40, 6)).astype(np.float32)
    queries = rng.standard_normal((9, 6)).astype(np.float32)
    labels = (rng.random((40, 4)) > 0.5).astype(np.int64) if multi_label else rng.integers(0, 5, 40)
    classifier = KNNClassifier(n_neighbors=3).fit(train, labels)
    distances = ((queries[:, None] - train[None]) ** 2).sum(axis=2)
    neighbors = np.argsort(distances, axis=1)[:, :3]
    votes = labels[neighbors] if multi_label else np.eye(5)[labels[neighbors]]
    probabilities = votes.mean(axis=1)
    np.testing.assert_allclose(classifier.predict_proba(queries), probabilities, rtol=1e-6)
    np.testing.assert_array_equal(
        classifier.predict(queries),
        probabilities > 0.5 if multi_label else probabilities.argmax(axis=1),
    )


def test_chunked_search_matches_exact_neighbors(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(1)
    train = rng.standard_normal((500, 64)).astype(np.float32)
    queries = rng.standard_normal((53, 64)).astype(np.float32)
    monkeypatch.setattr(knn, "_MAX_SCORE_ENTRIES", 500 * 8)  # 8 queries per chunk
    found = KNNClassifier(n_neighbors=5).fit(train, np.zeros(500, dtype=np.int64))._search(queries)
    expected = NearestNeighbors(n_neighbors=5, algorithm="brute").fit(train).kneighbors(queries)[1]
    np.testing.assert_array_equal(np.sort(found, axis=1), np.sort(expected, axis=1))


@pytest.mark.parametrize("centers", [(1e4, 1e4), (1e4, -1e4)], ids=["offset", "bimodal"])
def test_knn_neighbors_survive_large_feature_norms(centers: tuple[float, float]) -> None:
    rng = np.random.default_rng(0)
    train = (np.repeat(centers, 100)[:, None] + rng.standard_normal((200, 16))).astype(np.float32)
    queries = (np.repeat(centers, 5)[:, None] + rng.standard_normal((10, 16))).astype(np.float32)
    found = KNNClassifier(n_neighbors=5).fit(train, np.zeros(200, dtype=np.int64))._search(queries)
    distances = ((queries[:, None].astype(np.float64) - train[None]) ** 2).sum(axis=2)
    expected = np.argsort(distances, axis=1)[:, :5]
    np.testing.assert_array_equal(np.sort(found, axis=1), np.sort(expected, axis=1))


class TestKNNClassifier:
    def test_k_clamped_to_train_size(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((3, 8)).astype(np.float32)
        y = np.array([0, 1, 2], dtype=np.int64)
        clf = KNNClassifier(n_neighbors=10)
        clf.fit(X, y)
        np.testing.assert_allclose(clf.predict_proba(X), np.full((3, 3), 1 / 3), rtol=1e-6)
        np.testing.assert_array_equal(clf.predict(X), np.zeros(3))

    @pytest.mark.parametrize("n_neighbors", [0, -1, True, 1.5])
    def test_rejects_invalid_neighbor_count(self, n_neighbors):
        with pytest.raises(ValueError, match="positive integer"):
            KNNClassifier(n_neighbors=n_neighbors)


class TestBootstrapMAP:
    def test_bootstrap_map_basic(self):
        from geo_eval_harness import bootstrap_map

        rng = np.random.default_rng(0)
        n, c = 100, 5
        y_true = (rng.random((n, c)) > 0.7).astype(np.float32)
        for i in range(n):
            if y_true[i].sum() == 0:
                y_true[i, 0] = 1.0
        y_scores = rng.random((n, c)).astype(np.float32)

        mean, lo, hi = bootstrap_map(y_true, y_scores, n_boot=100, seed=42)
        draws = np.random.default_rng(42).integers(0, n, size=(100, n))
        reference = np.array(
            [average_precision_score(y_true[idx], y_scores[idx], average="micro") for idx in draws],
            dtype=np.float32,
        )
        assert mean == pytest.approx(average_precision_score(y_true, y_scores, average="micro"))
        np.testing.assert_allclose([lo, hi], np.percentile(reference, [2.5, 97.5]))

    def test_perfect_scores(self):
        from geo_eval_harness import bootstrap_map

        y_true = np.eye(5, dtype=np.float32)
        y_scores = np.eye(5, dtype=np.float32)

        assert bootstrap_map(y_true, y_scores, n_boot=50, seed=0) == pytest.approx((1.0, 1.0, 1.0))


class TestClassificationScores:
    def test_single_label_averages_over_classes_with_test_examples(self):
        y_true = np.array([0, 0, 0, 1])
        y_pred = np.array([0, 0, 2, 1])  # class 2 is predicted but has no test example

        scores = classification_scores(y_true, y_pred, np.empty((4, 3)))

        assert scores["precision"] == pytest.approx(1.0)
        assert scores["recall"] == pytest.approx((2 / 3 + 1.0) / 2)  # balanced accuracy
        assert scores["f1"] == pytest.approx((0.8 + 1.0) / 2)
        assert scores["micro_f1"] is None
        assert scores["macro_map"] is None

    def test_multilabel_macro_scores_skip_labels_without_positives(self):
        y_true = np.array([[1, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0]], dtype=np.float32)
        y_scores = np.array([[0.9, 0.8, 0.1], [0.8, 0.1, 0.1], [0.7, 0.6, 0.9], [0.1, 0.2, 0.1]])

        scores = classification_scores(y_true, y_scores > 0.5, y_scores)

        assert scores["precision"] == pytest.approx((1.0 + 0.5) / 2)
        assert scores["recall"] == pytest.approx(1.0)
        assert scores["f1"] == pytest.approx((1.0 + 2 / 3) / 2)
        assert scores["micro_f1"] == pytest.approx(8 / 10)  # the third label's error counts
        assert scores["macro_map"] == pytest.approx((1.0 + 0.5) / 2)

    def test_multilabel_edge_cases(self):
        one_label = classification_scores(
            np.array([[1], [0], [0]]), np.zeros((3, 1)), np.array([[0.4], [0.3], [0.2]])
        )
        assert one_label == {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "micro_f1": 0.0,
            "macro_map": 1.0,
        }
        no_positives = classification_scores(
            np.zeros((2, 2)), np.array([[1, 0], [0, 0]]), np.zeros((2, 2))
        )
        assert no_positives["micro_f1"] == 0.0
        assert no_positives["f1"] is None


class TestKNNGPUPath:
    @_cuda_available
    def test_gpu_predict_returns_numpy(self, singlelabel_data):
        d = singlelabel_data
        clf = KNNClassifier(n_neighbors=5, device="cuda")
        clf.fit(d["x_train"], d["y_train"])
        assert isinstance(clf.predict(d["x_test"]), np.ndarray)
        assert isinstance(clf.predict_proba(d["x_test"]), np.ndarray)


class TestUnifiedEvaluateKNN:
    def test_single_label(self, singlelabel_data):
        from geo_eval_harness import evaluate_knn

        d = singlelabel_data
        score, lo, hi, cal, _, _ = evaluate_knn(
            FeatureSplit(d["x_train"], d["y_train"]),
            FeatureSplit(d["x_test"], d["y_test"]),
            RunConfig.model_validate(
                {
                    "model": {"name": "rcf"},
                    "datasets": ["m-eurosat"],
                    "runtime": {"device": "cpu", "seed": 42},
                    "classification": {
                        "bootstrap_samples": 50,
                        "linear": {"refit_train_val": False},
                        "calibration": {"temp_scale": True},
                    },
                }
            ),
            device="cpu",
        )
        assert 0 <= lo <= score <= hi <= 1.0
        assert set(cal) == {"ece", "rms_ce", "mce"}
        for v in cal.values():
            assert 0.0 <= v <= 1.0

    def test_multi_label(self, multilabel_data):
        from geo_eval_harness import evaluate_knn

        d = multilabel_data
        score, lo, hi, cal, _, secondary = evaluate_knn(
            FeatureSplit(d["x_train"], d["y_train"]),
            FeatureSplit(d["x_test"], d["y_test"]),
            RunConfig.model_validate(
                {
                    "model": {"name": "rcf"},
                    "datasets": ["m-eurosat"],
                    "runtime": {"device": "cpu", "seed": 42},
                    "classification": {
                        "bootstrap_samples": 50,
                        "linear": {"refit_train_val": False},
                        "calibration": {"temp_scale": True},
                    },
                }
            ),
            device="cpu",
        )
        assert 0 <= lo <= score <= hi <= 1.0
        assert set(cal) == {"ece", "rms_ce", "mce"}
        clf = KNNClassifier(n_neighbors=5, device="cpu")
        clf.fit(d["x_train"], d["y_train"])
        x_test = d["x_test"]
        assert secondary == classification_scores(
            d["y_test"], clf.predict(x_test), clf.predict_proba(x_test)
        )


class TestUnifiedEvaluateLogistic:
    def test_single_label(self, singlelabel_data):
        from geo_eval_harness import evaluate_logistic

        d = singlelabel_data
        score, lo, hi, best_c, cal, cal_ts, _ = evaluate_logistic(
            FeatureSplits(
                FeatureSplit(d["x_train"], d["y_train"]),
                FeatureSplit(d["x_test"][:15], d["y_test"][:15]),
                FeatureSplit(d["x_test"][15:], d["y_test"][15:]),
            ),
            c_values=[0.1, 1.0],
            cfg=RunConfig.model_validate(
                {
                    "model": {"name": "rcf"},
                    "datasets": ["m-eurosat"],
                    "runtime": {"device": "cpu", "seed": 42},
                    "classification": {
                        "bootstrap_samples": 50,
                        "linear": {"refit_train_val": False},
                        "calibration": {"temp_scale": True},
                    },
                }
            ),
        )
        assert 0 <= lo <= score <= hi <= 1.0
        assert best_c in [0.1, 1.0]
        assert set(cal) == {"ece", "rms_ce", "mce"}
        assert set(cal_ts) == {"ece_ts", "rms_ce_ts", "mce_ts", "temperature"}
        assert cal_ts["temperature"] is not None
        assert cal_ts["temperature"] > 0

    def test_multi_label(self, multilabel_data):
        from geo_eval_harness import evaluate_logistic

        d = multilabel_data
        score, lo, hi, best_c, cal, cal_ts, _ = evaluate_logistic(
            FeatureSplits(
                FeatureSplit(d["x_train"], d["y_train"]),
                FeatureSplit(d["x_val"], d["y_val"]),
                FeatureSplit(d["x_test"], d["y_test"]),
            ),
            c_values=[0.01, 0.1, 1.0],
            cfg=RunConfig.model_validate(
                {
                    "model": {"name": "rcf"},
                    "datasets": ["m-bigearthnet"],
                    "runtime": {"device": "cpu", "seed": 42, "verbose": True},
                    "classification": {
                        "bootstrap_samples": 50,
                        "linear": {"refit_train_val": True},
                        "calibration": {"temp_scale": False},
                    },
                }
            ),
        )
        assert 0 <= lo <= score <= hi <= 1.0
        assert best_c in [0.01, 0.1, 1.0]
        assert set(cal) == {"ece", "rms_ce", "mce"}
        assert set(cal_ts) == {"ece_ts", "rms_ce_ts", "mce_ts", "temperature"}
        assert all(value is None for value in cal_ts.values())
