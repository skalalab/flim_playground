"""Grouped classification: whole groups (e.g. patients) are held out, never split."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.classify import run_classification
from src.tuned_threshold_classifier import TunedThresholdClassifierCV
from src.widgets.classification_widgets import columns_holding_every_class


def _memorisable(n_patients=12, cells=30, seed=0):
    """Each patient's classes sit at patient-specific random spots: a model can
    memorise seen patients but has nothing that carries over to a new one."""
    rng = np.random.default_rng(seed)
    rows = []
    for patient in range(n_patients):
        for label in ("A", "B"):
            centre = rng.uniform(-5, 5, size=2)
            for x, y in centre + rng.normal(scale=.1, size=(cells, 2)):
                rows.append((x, y, f"P{patient}", label))
    return pd.DataFrame(rows, columns=["x", "y", "patient", "classes"])


@pytest.mark.parametrize("n_folds, threshold, sampling", [
    (None, "Balanced Accuracy", "Oversampling"),   # leave-one-patient-out
    (4, "F1 Score", "Undersampling"),              # stratified group k-fold
])
def test_held_out_patients_are_never_seen_in_training(n_folds, threshold, sampling):
    df = _memorisable()
    params = {"n_estimators": 30}
    error, rows = run_classification(df[["x", "y", "classes"]], "Random Forest", .7, sampling,
                                     "None", threshold, params, 42)
    assert not error, error
    # Random cells from every patient land in train and test, so memorising scores well.
    assert rows["metrics"]["balanced_accuracy"] > .95

    error, grouped = run_classification(df, "Random Forest", .7, sampling, "None", threshold,
                                        params, 42, group_by="patient", n_folds=n_folds)
    assert not error, error
    assert grouped["metrics"]["balanced_accuracy"] < .75
    # Every row is predicted exactly once, by a model that never saw its patient.
    assert sorted(grouped["X_test"].index) == list(df.index)
    assert "patient" not in grouped["X_test"].columns
    assert grouped["threshold_values"] is None
    assert grouped["classifier"].feature_importances_.shape == (2,)
    header, *body, summary = grouped["per_group"]
    assert header == ["patient", "N", "Accuracy", "Balanced Accuracy", "AUC"]
    assert [row[0] for row in body] == sorted(df["patient"].unique())
    assert summary[0] == f"Mean ± SD across {n_folds or 12} folds"


def test_without_a_group_column_there_is_no_per_group_table():
    error, result = run_classification(_memorisable()[["x", "y", "classes"]], "Logistic Regression",
                                       .7, "None", "None", "None", {}, 42)
    assert not error and result["per_group"] is None


def test_a_group_missing_a_class_is_refused():
    df = _memorisable(n_patients=3)
    df = df[~((df["patient"] == "P1") & (df["classes"] == "B"))]
    error, result = run_classification(df, "Logistic Regression", .7, "None", "None", "None", {}, 42,
                                       group_by="patient")
    assert result is None and error == "Every patient must contain every class: P1 has no B"


def test_threshold_tuning_on_a_two_value_column_does_not_suggest_more_folds():
    """Two values leave one to train on in every fold, whatever the fold count."""
    error, result = run_classification(_memorisable(n_patients=2), "Logistic Regression", .7, "None",
                                       "None", "F1 Score", {}, 42, group_by="patient")
    # It starts from the split, then says what that leaves a model to train on.
    assert result is None and "Splitting by patient gives 2 folds" in error
    assert "each model trains on only 1 patient value" in error
    assert "set Folds" not in error and "random rows" in error


def test_threshold_tuning_with_too_few_folds_names_a_fold_count_that_works():
    def run(n_folds):
        return run_classification(_memorisable(n_patients=3), "Logistic Regression", .7, "None",
                                  "None", "F1 Score", {}, 42, group_by="patient", n_folds=n_folds)
    error, result = run(2)
    assert result is None and "cannot run with 2 folds" in error and "set Folds to 3" in error
    assert "Splitting the 3 patient values into 2 folds leaves one model only 1 patient value" in error
    assert not run(3)[0]


def test_threshold_tuning_folds_hold_out_whole_groups():
    calls = []

    class Recorder(LogisticRegression):
        def fit(self, X, y):
            calls.append(("fit", set(X[:, 0])))
            return super().fit(X, y)

        def predict_proba(self, X):
            calls.append(("score", set(X[:, 0])))
            return super().predict_proba(X)

    df = _memorisable(n_patients=6)
    groups = df["patient"].str[1:].astype(float)
    X = np.column_stack([groups, df["x"], df["y"]])   # column 0 carries the group
    TunedThresholdClassifierCV(Recorder(), random_state=0).fit(X, df["classes"].to_numpy(), groups)
    folds = calls[1:]   # calls[0] fits the final model on everything
    assert len(folds) == 10   # min(5, 6 groups) folds, one fit and one scoring each
    for (_, trained), (_, scored) in zip(folds[::2], folds[1::2]):
        assert trained and scored and not trained & scored


def test_split_choices_are_columns_where_every_value_has_every_class():
    labelled = pd.DataFrame({
        "classes": ["A", "B"] * 4,
        "patient": ["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4"],
        "dish": ["d1", "d1", "d2", "d2", "d3", "d4", "d3", "d4"],   # d3 only has A
        "batch": ["b1"] * 8,                                       # one value: nothing to hold out
    })
    assert columns_holding_every_class(labelled, ["patient", "dish", "batch"]) == ["patient"]


def _options_app():
    import pandas as pd
    import streamlit as st

    from src.widgets.classification_widgets import classifier_options_widget

    frame = pd.DataFrame({
        "treatment": ["ctrl", "drug"] * 6,
        "patient": [f"P{i // 2 % 3}" for i in range(12)],
        "dish": ["d1"] * 6 + ["d2", "d3"] * 3,   # d2 and d3 each hold one treatment only
        "feature": [float(i) for i in range(12)],
    })
    message, df_classify, *_, split_by, n_folds = classifier_options_widget(
        frame, ["treatment", "patient", "dish"],
        selected_features=["feature"], classifier="Random Forest")
    st.session_state["_returned"] = (message, list(df_classify.columns) if df_classify is not None else None,
                                     split_by, n_folds)


def test_split_controls_offer_only_balanced_columns_and_default_to_leave_one_out(isolated_config_paths):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_options_app).run(timeout=30)
    assert not at.exception
    split = at.selectbox(key="analysis_control_split_by")
    assert split.options == ["None (random rows)", "patient"]
    assert at.session_state["_returned"] == ("", ["feature", "classes"], None, None)
    at.slider(key="analysis_control_train_size").set_value(0.8).run(timeout=30)

    split.set_value("patient").run(timeout=30)
    assert not at.exception
    # Folds take the train size's place: every fold trains on all groups but one.
    assert not [s for s in at.slider if s.key == "analysis_control_train_size"]
    assert at.number_input(key="analysis_control_n_folds").value == 3
    assert at.session_state["_returned"] == ("", ["feature", "patient", "classes"], "patient", 3)
    assert any("testing one patient at a time with a model trained on the other 2 (3 folds)" in m.value
               for m in at.markdown)

    # A choice that stops qualifying (patient is now what we classify by) falls back to None.
    at.multiselect(key="classify_by_multiselect").set_value(["patient"]).run(timeout=30)
    assert not at.exception
    assert at.selectbox(key="analysis_control_split_by").value == "None"
    assert at.slider(key="analysis_control_train_size").value == 0.8   # kept while hidden


def test_folds_help_names_the_chosen_number_of_folds(isolated_config_paths):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_options_app).run(timeout=30)
    at.selectbox(key="analysis_control_split_by").set_value("patient").run(timeout=30)
    assert at.number_input(key="analysis_control_n_folds").help == (
        "Splits the 3 patient values into 3 folds of 1. "
        "Trains 3 models, each tested on one fold and trained on the other 2.")
    at.number_input(key="analysis_control_n_folds").set_value(2).run(timeout=30)
    assert at.number_input(key="analysis_control_n_folds").help == (
        "Splits the 3 patient values into 2 folds of 1–2. "
        "Trains 2 models, each tested on one fold and trained on the other fold.\n\n"
        "Set Folds to 3 to test one patient at a time.")


def test_status_line_gives_the_same_fold_size_as_the_help(isolated_config_paths):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_options_app).run(timeout=30)
    at.selectbox(key="analysis_control_split_by").set_value("patient").run(timeout=30)
    at.number_input(key="analysis_control_n_folds").set_value(2).run(timeout=30)
    assert "folds of 1–2" in at.number_input(key="analysis_control_n_folds").help
    assert any("testing 1–2 patient values at a time with a model trained on the rest (2 folds)"
               in m.value for m in at.markdown)


def _two_split_columns_app():
    import pandas as pd
    import streamlit as st

    from src.widgets.classification_widgets import classifier_options_widget

    frame = pd.DataFrame({
        "treatment": ["ctrl", "drug"] * 12,
        "patient": [f"P{i // 2}" for i in range(24)],   # 12 values, each with both treatments
        "site": [f"S{i % 3}" for i in range(24)],       # 3 values, each with both treatments
        "feature": [float(i) for i in range(24)],
    })
    *_, n_folds = classifier_options_widget(
        frame, ["treatment", "patient", "site"],
        selected_features=["feature"], classifier="Random Forest")
    st.session_state["_n_folds"] = n_folds


def test_folds_default_to_the_number_of_values_in_the_chosen_column(isolated_config_paths):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_two_split_columns_app).run(timeout=30)
    at.selectbox(key="analysis_control_split_by").set_value("patient").run(timeout=30)
    assert at.number_input(key="analysis_control_n_folds").value == 12   # one per patient, no cap
    assert at.session_state["_n_folds"] == 12
    at.number_input(key="analysis_control_n_folds").set_value(4).run(timeout=30)
    # Another column starts at its own count, and coming back does not keep the 4 set for patients.
    at.selectbox(key="analysis_control_split_by").set_value("site").run(timeout=30)
    assert at.number_input(key="analysis_control_n_folds").value == 3
    at.selectbox(key="analysis_control_split_by").set_value("patient").run(timeout=30)
    assert at.number_input(key="analysis_control_n_folds").value == 12
    assert not at.exception


def test_overall_metrics_lead_with_balanced_accuracy():
    from src.classify import overall_metric_rows

    # 80 "A" and 20 "B", and a model that always says "A": accuracy flatters it,
    # balanced accuracy and AUC show it is guessing.
    y = np.array(["A"] * 80 + ["B"] * 20)
    always_a = {"y_test": y, "y_pred": np.full(100, "A"), "y_score": np.tile([.6, .4], (100, 1)),
                "y_train": np.zeros(250), "folds": None}
    assert overall_metric_rows(always_a) == [
        ["Metric", "Value"],
        ["Balanced Accuracy", "0.5000"],
        ["Accuracy", "0.8000"],
        ["AUC", "0.5000"],
        ["N (Train / Test)", "250 / 100"],
    ]


def test_grouped_overall_metrics_are_mean_and_sd_across_folds():
    from src.classify import overall_metric_rows

    df = _memorisable(n_patients=4)
    error, result = run_classification(df, "Logistic Regression", .7, "None", "None", "None", {}, 42,
                                       group_by="patient")
    assert not error, error
    rows = overall_metric_rows(result)
    assert [row[0] for row in rows[1:]] == ["Balanced Accuracy", "Accuracy", "AUC", "N (Tested)"]
    assert all(" ± " in row[1] for row in rows[1:4])
    assert rows[-1][1] == f"{len(df)} in 4 folds"


def _results_app():
    import matplotlib
    matplotlib.use("Agg")   # the Streamlit server does this itself; AppTest does not
    import numpy as np
    import pandas as pd

    from src.classify import run_classification
    from src.widgets.classification_widgets import classification_plot_widget

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=60), "b": rng.normal(size=60),
                       "classes": np.repeat(["x", "y"], 30)})
    _, result = run_classification(df, "Random Forest", .7, "None", "None", "None", {}, 42)
    classification_plot_widget(result, "Random Forest", "None")


@pytest.mark.parametrize("open_", [True, False])
def test_the_chevron_hides_only_the_metrics_tables(open_):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_results_app)
    at.session_state["performance_metrics_open"] = open_
    at.run(timeout=60)
    assert not at.exception
    tables = [el for el in at.get("html") if "fp-metrics" in el.proto.body]
    assert len(tables) == (2 if open_ else 0)
    assert len(at.get("image")) == 3   # ROC, confusion matrix, feature importance


@pytest.mark.parametrize("sampling", ["Oversampling", "Undersampling"])
def test_threshold_tuning_never_scores_a_row_it_trained_on(sampling):
    """Resampling runs inside each inner fold: an oversampled duplicate of a validation
    row must not be in that fold's training rows."""
    from src.classify import _fit_predict

    calls = []

    class Recorder(LogisticRegression):
        def fit(self, X, y):
            calls.append(("fit", set(np.asarray(X)[:, 0])))
            return super().fit(X, y)

        def predict_proba(self, X):
            calls.append(("score", set(np.asarray(X)[:, 0])))
            return super().predict_proba(X)

    rng = np.random.default_rng(0)
    X = np.column_stack([np.arange(120), rng.normal(size=120)])   # column 0 names the row
    y = np.array(["A"] * 90 + ["B"] * 30)
    X_test = np.column_stack([np.arange(1000, 1010), rng.normal(size=10)])
    _fit_predict(Recorder(), "Balanced Accuracy", sampling, X, y, X_test, 0)
    folds = [(trained, scored) for (kind, trained), (next_kind, scored) in zip(calls, calls[1:])
             if kind == "fit" and next_kind == "score" and scored <= set(range(120))]
    assert len(folds) == 5
    for trained, scored in folds:
        assert not trained & scored


def test_each_fold_plots_its_own_rows_model_and_threshold():
    from src.classify import fold_plot_inputs

    df = _memorisable(n_patients=4)
    error, result = run_classification(df, "Random Forest", .7, "None", "None", "Balanced Accuracy",
                                       {"n_estimators": 20}, 42, group_by="patient")
    assert not error, error
    assert fold_plot_inputs(result)[0] is result["y_test"]   # None: every fold pooled, as before
    header, *by_patient, _ = result["per_group"]
    for fold, detail in enumerate(result["fold_details"]):
        y_test, y_pred, y_score, metrics, threshold, model = fold_plot_inputs(result, fold)
        patient_row = by_patient[fold]   # leave-one-out: fold k holds out the k-th patient
        assert detail["held_out"] == patient_row[0]
        assert len(y_test) == len(y_pred) == len(y_score) == int(patient_row[1])
        assert f"{metrics['accuracy']:.4f}" == patient_row[2]
        assert 0 < threshold < 1   # that fold's own tuned threshold
        assert model.feature_importances_ is detail["feature_importances"]
    assert np.allclose(np.mean([d["feature_importances"] for d in result["fold_details"]], axis=0),
                       result["classifier"].feature_importances_)


def _grouped_results_app():
    import matplotlib
    matplotlib.use("Agg")
    import streamlit as st

    from src import classify
    from src.classify import run_classification
    from src.widgets.classification_widgets import classification_plot_widget
    from tests.test_classify_grouped import _memorisable

    _, result = run_classification(_memorisable(n_patients=3), "Random Forest", .7, "None", "None", "None",
                                   {"n_estimators": 10}, 42, group_by="patient")
    drawn = classify.plot_roc_curve

    def recorded(*args, folds, **kwargs):
        st.session_state["roc_folds"] = folds   # what the widget hands the ROC plot
        return drawn(*args, folds=folds, **kwargs)
    classify.plot_roc_curve = recorded
    try:
        classification_plot_widget(result, "Random Forest", "None")
    finally:
        classify.plot_roc_curve = drawn


def test_the_fold_picker_redraws_the_plots_for_one_fold():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_grouped_results_app).run(timeout=60)
    assert not at.exception
    picker = at.selectbox(key="classification_plot_fold")
    assert picker.options == ["All folds", "Fold 1: P0", "Fold 2: P1", "Fold 3: P2"]
    pooled = [img.proto.imgs[0].url for img in at.get("image")]
    # Without each row's fold the app would draw no thin curves while the exported script still did.
    assert sorted(set(at.session_state["roc_folds"])) == [0, 1, 2]
    picker.set_value(1).run(timeout=60)
    assert not at.exception
    assert at.session_state["roc_folds"] is None, "one fold has no other folds to draw"
    assert len(at.get("image")) == 3
    assert [img.proto.imgs[0].url for img in at.get("image")] != pooled
