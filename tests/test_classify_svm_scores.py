"""An SVM's scores follow its own decision values, so the ROC curve, the labels and a tuned
threshold all read one ranking. scikit-learn's separate probability fit could reverse it."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.classify import _auc, run_classification

FEATURES = [f"f{i}" for i in range(6)]


def _frame(X, labels):
    return pd.DataFrame(X, columns=FEATURES).assign(classes=labels)


def _rare_and_weak():
    """A quarter of the rows are a class that differs only a little. With this seed
    scikit-learn's probability fit came out reversed: AUC 0.32 for a ranking worth 0.68."""
    rng = np.random.default_rng(66)
    rare = rng.random(600) < .25
    X = rng.normal(size=(600, 6))
    X[:, :2] += .4 * rare[:, None]
    return _frame(X, np.where(rare, "rare", "common"))


@pytest.mark.parametrize("class_weight", ["None", "Balanced"])
@pytest.mark.parametrize("tuning", ["None", "Balanced Accuracy"])
def test_svm_roc_and_labels_follow_the_models_own_ranking(class_weight, tuning):
    error, result = run_classification(_rare_and_weak(), "SVM", .7, "None", class_weight, tuning, None, 66)
    assert not error, error
    rare, score = np.asarray(result["y_test"]) == "rare", result["y_score"]
    decision = result["classifier"].decision_function(result["X_test"].to_numpy())
    np.testing.assert_allclose(score.sum(axis=1), 1)
    assert roc_auc_score(rare, score[:, 1]) == roc_auc_score(rare, decision) > .5
    # The label is the score cut at the threshold the legend names.
    np.testing.assert_array_equal(np.asarray(result["y_pred"]) == "rare", score[:, 1] >= result["threshold_values"])
    if class_weight == "Balanced":
        assert 0 < (np.asarray(result["y_pred"]) == "rare").mean() < 1   # so the cut is really tested


def test_svm_with_three_classes_labels_the_class_it_scores_highest():
    rng = np.random.default_rng(3)
    y = rng.choice(3, size=600, p=[.6, .25, .15])
    X = rng.normal(size=(600, 6))
    X[:, 0] += .4 * (y == 1)
    X[:, 1] += .4 * (y == 2)
    error, result = run_classification(_frame(X, np.array(["a", "b", "c"])[y]), "SVM", .7, "None", "Balanced",
                                       "None", None, 3)
    assert not error, error
    truth, score = np.asarray(result["y_test"]), result["y_score"]
    np.testing.assert_allclose(score.sum(axis=1), 1)   # the table's AUC needs rows that sum to 1
    assert np.isfinite(_auc(truth, score, np.unique(truth)))
    assert set(result["y_pred"]) == {"a", "b", "c"}
    np.testing.assert_array_equal(result["y_pred"], np.array(["a", "b", "c"])[score.argmax(axis=1)])
