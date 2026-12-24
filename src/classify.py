import html
from copy import deepcopy
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from scipy.special import softmax
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    LeaveOneGroupOut,
    StratifiedGroupKFold,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC

from src.tuned_threshold_classifier import TunedThresholdClassifierCV


def _sampler(sampling_method, random_state):
    if sampling_method == "Undersampling":
        return RandomUnderSampler(random_state=random_state)
    if sampling_method == "Oversampling":
        return RandomOverSampler(random_state=random_state)
    return None

def prepare_data(df, splits, random_state):
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    try:
        X_train, X_test, y_train, y_test =  train_test_split(X, y, test_size=1-splits, random_state=random_state, stratify=y)   # keeps original class fractions
    except ValueError as e:
        return f"Error splitting data: {e}", None, None, None, None
    return "", X_train, X_test, y_train, y_test

def calculate_roc_curve(num_classes, y_test, y_score, classes=None):
    if classes is None:
        classes = np.unique(y_test)
    y_test_binarized = label_binarize(y_test, classes=classes)
    if num_classes == 2:
        # label_binarize marks class 1 positive; invert to plot class 0's ROC.
        y_test_first_class = 1 - y_test_binarized  
        fpr, tpr, _ = roc_curve(y_test_first_class, y_score[:,0])  # Probabilities for the first class
        roc_auc = auc(fpr, tpr)
        return fpr, tpr, roc_auc, classes[0]
    else:
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        for i in range(num_classes):
            fpr[i], tpr[i], _ = roc_curve(y_test_binarized[:, i], y_score[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        return fpr, tpr, roc_auc, classes

def plot_roc_curve(y_test, y_score, axis_label_size=12, legend_size=12, metrics=None, threshold_value=None,
                   folds=None):
    """Plot the ROC curve of these rows, one curve per class when there are more than two.

    With ``folds`` (each row's fold) the curve pools every fold's rows: each row has one score,
    from the model that never saw its fold, and one cutoff applies to them all. Each fold's own
    curve is drawn thin behind it. The pooled AUC also compares rows of different folds, so it
    is not the mean AUC of the Overall Metrics table. The operating point is one dot, at the rates
    of the pooled confusion matrix. With two classes it lies on the pooled curve when every fold
    used the same threshold, and may sit beside it when each fold tuned its own. With more classes
    a label compares every class's score, so a point may sit beside its one-against-the-rest curve.
    """
    classes = np.unique(y_test)
    num_classes = len(classes)
    result = calculate_roc_curve(num_classes, y_test, y_score, classes=classes)
    fold_curves = []
    if folds is not None:
        parts = [np.flatnonzero(folds == fold) for fold in np.unique(folds)]
        y_test = np.asarray(y_test)
        fold_curves = [calculate_roc_curve(num_classes, y_test[rows], y_score[rows], classes=classes) for rows in parts]

    fig, ax = plt.subplots()

    def plot_folds(curves, **style):
        """Each fold's own ``(fpr, tpr)`` curve, thin, behind the pooled one."""
        for fpr, tpr in curves:
            ax.plot(fpr, tpr, linewidth=0.8, zorder=1, **style)
            style.pop("label", None)   # one legend entry for them all

    pooled_width = 2.5 if fold_curves else None   # heavier than the folds' curves behind it

    if num_classes <= 10:
        colors = plt.cm.tab10(np.linspace(0, 1, num_classes))
    else:
        colors = plt.cm.tab20(np.linspace(0, 1, num_classes))
    
    if num_classes == 2:
        fpr, tpr, roc_auc, positive_class = result
        # Show which class the ROC represents
        ax.plot(fpr, tpr, label=f"{positive_class} (AUC = {roc_auc:.2f})", color=colors[0], linewidth=pooled_width)
        if fold_curves:
            aucs = [fold[2] for fold in fold_curves]
            plot_folds([fold[:2] for fold in fold_curves], color="0.6",
                       label=f"Each fold (AUC {min(aucs):.2f}–{max(aucs):.2f})")
        
        if metrics is not None and 'per_class' in metrics:
            # Per-class metrics use string keys; this ROC represents class 0.
            pos_class_str = str(positive_class)
            if pos_class_str in metrics['per_class']:
                cls_metrics = metrics['per_class'][pos_class_str]
                op_fpr = 1 - cls_metrics['specificity']
                op_tpr = cls_metrics['recall']
                
                threshold_label = ''
                if threshold_value is not None:
                    # Convert the classifier's class-1 threshold to class-0 probability.
                    threshold_label += f'Threshold ≥ {1 - threshold_value:.2f}'
                elif folds is not None:
                    # All folds share no one threshold to name, so the point takes its usual
                    # name on a ROC plot: the two rates the predicted labels actually reached.
                    threshold_label = "Operating point"
                
                ax.scatter(op_fpr, op_tpr, c='red', s=100, zorder=5, label=threshold_label)
    else:
        fpr, tpr, roc_auc, classes = result

        # Extract threshold values for label display only
        threshold_array = None
        if threshold_value is not None:
            threshold_array = np.asarray(threshold_value)
        
        for i in range(num_classes):
            # Build label with AUC and normalization factor if available
            if threshold_array is not None and len(threshold_array) == num_classes and threshold_array[i] is not None:
                label = f"{classes[i]} (AUC={roc_auc[i]:.2f}, norm={threshold_array[i]:.2f})"
            else:
                label = f"{classes[i]} (AUC={roc_auc[i]:.2f})"
            ax.plot(fpr[i], tpr[i], label=label, color=colors[i], linewidth=pooled_width)
            # In the class's own colour: grey lines could not be told apart between classes.
            plot_folds([(fold[0][i], fold[1][i]) for fold in fold_curves], color=colors[i], alpha=0.4)

            if metrics is not None and 'per_class' in metrics:
                class_str = str(classes[i])
                if class_str in metrics['per_class']:
                    cls_metrics = metrics['per_class'][class_str]
                    op_fpr = 1 - cls_metrics['specificity']
                    op_tpr = cls_metrics['recall']
                    
                    ax.scatter(op_fpr, op_tpr, 
                             c=colors[i], s=100, zorder=5, marker='s', 
                             edgecolors='black', linewidths=1.5)
    
    ax.plot([0, 1], [0, 1], 'k--', label="Random Chance")
    ax.set_xlabel("False Positive Rate", fontsize=axis_label_size)
    ax.set_ylabel("True Positive Rate", fontsize=axis_label_size)
    ax.set_title("ROC Curve", fontsize=axis_label_size)
    ax.tick_params(axis='both', labelsize=axis_label_size - 2)
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()
    ax.apply_aspect()
    legend = ax.legend(loc="lower right", fontsize=legend_size)
    # A legend wider than the plot would cover the y-axis, so its text shrinks to fit (0.95 leaves the margin).
    fit = 0.95 * ax.get_window_extent().width / legend.get_window_extent().width
    if fit < 1:
        ax.legend(loc="lower right", fontsize=legend_size * fit)
    return fig

def plot_confusion_matrix(y_test, y_pred, axis_label_size=12, legend_size=12):
    """Plot the confusion matrix, computed separately for plotting.

    Each square shows its share of the true label over its count, and is shaded by the
    share, so the diagonal is each class's recall. ``legend_size`` sizes the text in the squares.
    """
    classes = np.unique(y_test)
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    share = cm / cm.sum(axis=1, keepdims=True)
    
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay(confusion_matrix=share, display_labels=classes).plot(
        cmap='Blues', ax=ax, colorbar=False, include_values=False, im_kw={'vmin': 0, 'vmax': 1})
    size = min(legend_size, 64 / len(classes))  # 64 points over the class count is about the largest that fits a square.
    for (row, column), part in np.ndenumerate(share):
        style = {'ha': 'center', 'color': 'white' if part > 0.65 else 'black'}
        ax.text(column, row, f"{part:.1%}", va='bottom', fontsize=size, **style)
        ax.text(column, row + 0.08, f"n = {cm[row, column]:,}", va='top', fontsize=size * 0.6, **style)
    ax.set_title("Confusion Matrix", fontsize=axis_label_size)
    ax.set_xlabel("Predicted Label", fontsize=axis_label_size)
    ax.set_ylabel("True Label", fontsize=axis_label_size)
    ax.tick_params(axis='both', labelsize=axis_label_size - 2)
    names = ax.get_xticklabels()
    if max(name.get_window_extent().width for name in names) > ax.get_window_extent().height / len(classes):
        for name in names:   # Names wider than their square would run together.
            name.set(rotation=45, ha='right', rotation_mode='anchor')
    ax.set_aspect('equal', adjustable='box')
    return fig

def plot_feature_importance(classifier, feature_names, axis_label_size=12):
    # About twice as wide as the other two plots, like its place on the page, so equal font sizes look equal.
    fig, ax = plt.subplots(figsize=(10, 5))
    feature_importances = pd.Series(classifier.feature_importances_, index=feature_names)
    feature_importances = feature_importances.sort_values(ascending=False)
    # Draw on this figure's own axes: Streamlit renders visitors in parallel threads, and
    # pyplot's "current axes" is shared between them.
    ax.barh(
        feature_importances.index,
        feature_importances.values,
        color="skyblue",
        edgecolor="black",
        height=0.8
    )
    # No x-axis label, as in scikit-learn's own gradient boosting example: the title names the
    # bars (impurity-based importances, which sum to 1).
    ax.set_ylabel("Features", fontsize=axis_label_size)
    ax.set_title('Feature Importances', fontsize=axis_label_size)
    for label in ax.get_xticklabels():
        label.set(rotation=45, ha='right', fontsize=axis_label_size - 2)
    for label in ax.get_yticklabels():
        # 200 points over the feature count is about the largest that fits a row.
        label.set_fontsize(min(axis_label_size - 2, 200 / len(feature_names)))
    ax.invert_yaxis()
    return fig

def calculate_metrics(y_test, y_pred):
    """Calculate classification metrics from one shared confusion matrix.

    Return ``accuracy``, ``balanced_accuracy``, ``per_class`` (keyed by the class as a
    string), ``confusion_matrix`` and ``classes``.
    """
    classes, support_per_class = np.unique(y_test, return_counts=True)
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    
    num_classes = len(classes)
    total_samples = np.sum(cm)
    
    precision_per_class = np.zeros(num_classes)
    recall_per_class = np.zeros(num_classes)
    specificity_per_class = np.zeros(num_classes)
    youdens_j_per_class = np.zeros(num_classes)
    f1_per_class = np.zeros(num_classes)
    
    for i in range(num_classes):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp
        tn = total_samples - (tp + fp + fn)
        
        if (tp + fp) > 0:
            precision_per_class[i] = tp / (tp + fp)
        else:
            precision_per_class[i] = 0.0
        
        if (tp + fn) > 0:
            recall_per_class[i] = tp / (tp + fn)
        else:
            recall_per_class[i] = 0.0
        
        if (tn + fp) > 0:
            specificity_per_class[i] = tn / (tn + fp)
        else:
            specificity_per_class[i] = 0.0
        
        youdens_j_per_class[i] = recall_per_class[i] + specificity_per_class[i] - 1.0
        
        if (precision_per_class[i] + recall_per_class[i]) > 0:
            f1_per_class[i] = 2 * (precision_per_class[i] * recall_per_class[i]) / (precision_per_class[i] + recall_per_class[i])
        else:
            f1_per_class[i] = 0.0
    
    accuracy = np.trace(cm) / total_samples if total_samples > 0 else 0.0
    overall_balanced_accuracy = np.mean(recall_per_class)
    
    per_class_metrics = {}
    for i, cls in enumerate(classes):
        per_class_metrics[str(cls)] = {
            'n': int(support_per_class[i]),
            'precision': precision_per_class[i],
            'recall': recall_per_class[i],
            'specificity': specificity_per_class[i],
            'youdens_j': youdens_j_per_class[i],
            'f1_score': f1_per_class[i]
        }
    
    return {
        'accuracy': accuracy,
        'balanced_accuracy': overall_balanced_accuracy,
        'per_class': per_class_metrics,
        'confusion_matrix': cm,
        'classes': classes
    }

def _auc(y_true, y_score, classes):
    """ROC AUC for these rows: positive-class column when binary, one-vs-rest macro
    otherwise. NaN when a class is missing from the rows."""
    try:
        if len(classes) == 2:
            return roc_auc_score(np.asarray(y_true) == classes[1], y_score[:, 1])
        return roc_auc_score(y_true, y_score, multi_class="ovr", labels=classes)
    except ValueError:
        return np.nan


def overall_metric_rows(result):
    """Rows of the Overall Metrics table as strings: header, balanced accuracy, accuracy,
    AUC, then the row counts.

    Balanced accuracy leads because plain accuracy flatters a model that favours the
    largest class. Grouped runs give each score as mean ± SD across folds. The exported
    script prints the same rows, so this is the parity contract.
    """
    y_test, y_pred = np.asarray(result["y_test"]), np.asarray(result["y_pred"])
    y_score = np.asarray(result["y_score"])
    classes = np.unique(y_test)
    folds = result.get("folds")
    parts = ([np.arange(len(y_test))] if folds is None
             else [np.flatnonzero(folds == fold) for fold in np.unique(folds)])

    scores = {"Balanced Accuracy": [], "Accuracy": [], "AUC": []}
    for rows in parts:
        metrics = calculate_metrics(y_test[rows], y_pred[rows])
        scores["Balanced Accuracy"].append(metrics["balanced_accuracy"])
        scores["Accuracy"].append(metrics["accuracy"])
        scores["AUC"].append(_auc(y_test[rows], y_score[rows], classes))
    def shown(values):
        if np.isnan(values).any():
            return "n/a"
        if folds is None:
            return f"{values[0]:.4f}"
        return f"{np.mean(values):.4f} ± {np.std(values, ddof=1):.4f}"

    rows = [["Metric", "Value"]] + [[name, shown(values)] for name, values in scores.items()]
    if folds is None:
        rows.append(["N (Train / Test)", f"{len(result['y_train'])} / {len(y_test)}"])
    else:
        rows.append(["N (Tested)", f"{len(y_test)} in {len(parts)} folds"])
    return rows


PER_CLASS_FIELDS = ("precision", "recall", "specificity", "youdens_j", "f1_score")
PER_CLASS_HEADER = ["Class", "N", "Precision", "Recall", "Specificity", "Youden's J", "F1 Score"]
# Which column a threshold-tuning method optimised, marked red in the table.
_TUNED_COLUMN = {"Balanced Accuracy": "Recall", "F1 Score": "F1 Score"}

_METRIC_TABLE_STYLES = (
    "<style>"
    # Styled like Streamlit's Markdown tables; currentColor keeps the borders right in
    # dark mode. A table wider than its column scrolls inside it instead of being cut off.
    ".fp-metrics {overflow-x: auto; max-width: 100%;}"
    # 14px like the page's other text, and snug padding, so both tables fit side by side at 1280px.
    ".fp-metrics table {border-collapse: collapse; font-size: 0.875rem; font-variant-numeric: tabular-nums;"
    " margin-bottom: 1rem;}"
    ".fp-metrics th, .fp-metrics td {padding: 0.375rem 0.5rem; text-align: left; white-space: nowrap;"
    " line-height: 1.6; vertical-align: middle;"
    " border: 1px solid color-mix(in srgb, currentColor 10%, transparent);}"
    ".fp-metrics th {font-weight: 700;}"
    ".fp-metrics .fp-tuned {color: red;}"
    "</style>"
)


def per_class_metric_rows(metrics_dict):
    """Rows of the per-class table as strings: header, one row per class, and an
    unweighted Average row when there is more than one class.

    The exported script prints the same rows, so this is the parity contract.
    """
    per_class = metrics_dict.get("per_class") or {}
    rows = [list(PER_CLASS_HEADER)]
    for label, result in per_class.items():
        rows.append([str(label), str(result["n"]), *(f"{result[field]:.4f}" for field in PER_CLASS_FIELDS)])
    class_count = len(per_class)
    if class_count > 1:
        total_n = sum(result["n"] for result in per_class.values())
        rows.append(["Average", f"{total_n / class_count:.2f}",
                     *(f"{sum(result[field] for result in per_class.values()) / class_count:.4f}"
                       for field in PER_CLASS_FIELDS)])
    return rows


def create_per_class_metrics_table(metrics_dict, threshold_method):
    """The per-class metrics as an HTML table for ``st.html``; the tuned metric is red."""
    return _metric_table_html(per_class_metric_rows(metrics_dict), _TUNED_COLUMN.get(threshold_method))


def create_overall_metrics_table(result):
    """The overall metrics as an HTML table for ``st.html``."""
    return _metric_table_html(overall_metric_rows(result))


def _metric_table_html(table_rows, tuned=None):
    """Rows (header first) as an HTML table; the ``tuned`` column is red.

    Class values come from the file and are escaped into fixed markup. ``st.html``
    parses no Markdown, so a value may hold HTML, pipes, backticks or line breaks
    without changing the table, and the sanitizer stands behind the escaping.
    """
    header, *body = table_rows

    def cell(tag, column, value):
        text = html.escape(str(value))
        # Red on the text, not the cell, so the cell borders keep the table's colour.
        if column == tuned:
            text = f'<span class="fp-tuned">{text}</span>'
        return f"<{tag}>{text}</{tag}>"

    head = "<tr>" + "".join(cell("th", column, column) for column in header) + "</tr>"
    if body:
        rows = "".join(
            "<tr>" + "".join(cell("td", column, value) for column, value in zip(header, row)) + "</tr>"
            for row in body)
    else:
        rows = "<tr><td>No data</td>" + "<td>-</td>" * (len(header) - 1) + "</tr>"
    return (f'{_METRIC_TABLE_STYLES}<div class="fp-metrics"><table>'
            f"<thead>{head}</thead><tbody>{rows}</tbody></table></div>")


class DecisionSVC(SVC):
    """An SVC that scores each class with its own decision values, squashed so a row sums to 1.

    SVC(probability=True) takes its probabilities from a second fit on internal folds. With a
    rare class and a weak difference that fit can come out reversed, so the ROC curve mirrored
    the model's own ranking (9 of 80 two-class runs, 16 of 240 three-class curves, 2026-12-23)
    and threshold tuning cut the reversed scores. Here a higher decision value always gives a
    higher score, so labels, thresholds and ROC curve follow one rule: untuned, the label is
    the class with the highest score. The scores rank rows; they are not calibrated probabilities.
    """

    def predict_proba(self, X):
        decision = self.decision_function(X)
        if decision.ndim == 1:   # two classes: one value, positive for the second class
            decision = np.column_stack([np.zeros_like(decision), decision])
        return softmax(decision, axis=1)


def _build_classifier(method, class_weight, classifier_params, random_state):
    params = dict(classifier_params or {})

    if method == "Random Forest":
        params.pop("class_weight", None)
        params.pop("random_state", None)
        params.pop("n_jobs", None)
        # Fit independently seeded trees across all available cores.
        return RandomForestClassifier(random_state=random_state, class_weight=class_weight,
                                      n_jobs=-1, **params)
    if method == "Gradient Boosting":
        params.pop("random_state", None)
        return GradientBoostingClassifier(random_state=random_state, **params)
    if method == "SVM":
        params.pop("probability", None)
        params.pop("class_weight", None)
        params.pop("random_state", None)
        svm_params = {
            "kernel": "linear",
            # With three or more classes, the label is then exactly the highest decision value.
            "break_ties": True,
            "random_state": random_state,
            "class_weight": class_weight,
        }
        svm_params.update(params)
        return make_pipeline(StandardScaler(), DecisionSVC(**svm_params))
    if method == "Logistic Regression":
        params.pop("class_weight", None)
        params.pop("random_state", None)
        solver = params.get("solver", "lbfgs")
        regularization = str(params.pop("regularization", "l2")).lower()

        allowed_regularization_by_solver = {
            "lbfgs": ["l2", "none"],
            "liblinear": ["l1", "l2"],
            "newton-cg": ["l2", "none"],
            "newton-cholesky": ["l2", "none"],
            "sag": ["l2", "none"],
            "saga": ["l1", "l2", "elasticnet", "none"],
        }
        allowed_regularization = allowed_regularization_by_solver.get(solver, ["l2"])
        if regularization not in allowed_regularization:
            raise ValueError(f"Regularization '{regularization}' is not supported by solver '{solver}'")

        logistic_params = {
            "random_state": random_state,
            "max_iter": 10000,
            "class_weight": class_weight,
        }
        allowed_logistic_params = {"solver", "C", "max_iter", "tol", "fit_intercept", "l1_ratio"}
        logistic_params.update({k: v for k, v in params.items() if k in allowed_logistic_params})

        # scikit-learn 1.8+ path: drive regularization with l1_ratio/C.
        if regularization == "l2":
            logistic_params["l1_ratio"] = 0.0
        elif regularization == "l1":
            logistic_params["l1_ratio"] = 1.0
        elif regularization == "elasticnet":
            logistic_params["l1_ratio"] = float(logistic_params.get("l1_ratio", 0.5))
        elif regularization == "none":
            # Near-unregularized setting without triggering deprecation warnings.
            logistic_params["C"] = 1e12
            logistic_params["l1_ratio"] = 0.0

        return make_pipeline(StandardScaler(), LogisticRegression(**logistic_params))

    raise ValueError(f"Unsupported classification method: {method}")


def _fit_predict(classifier, threshold_method, sampling_method, X_train, y_train, X_test, random_state,
                 groups=None):
    """Resample, fit, tune thresholds if asked (with folds that hold out whole groups when
    groups are given), and predict X_test: (classifier, y_pred, y_score, thresholds).

    The sampler is part of the estimator, so threshold tuning resamples each inner training
    fold on its own and scores untouched validation rows: an oversampled duplicate never
    sits on both sides. The final model is still fit on all resampled training rows.
    """
    sampler = _sampler(sampling_method, random_state)
    estimator = classifier if sampler is None else ImbPipeline([("sampler", sampler), ("classifier", classifier)])
    if threshold_method in ["Balanced Accuracy", "F1 Score"]:
        scoring = {"Balanced Accuracy": "balanced_accuracy", "F1 Score": "f1_macro"}[threshold_method]
        tuned = TunedThresholdClassifierCV(
            deepcopy(estimator), scoring=scoring, random_state=random_state,
        ).fit(X_train, y_train, groups)
        thresholds = tuned.best_threshold_ if tuned.n_classes_ == 2 else tuned.best_thresholds_
        fitted, y_pred, y_score = tuned.estimator, tuned.predict(X_test), tuned.predict_proba(X_test)
    else:
        fitted = estimator.fit(X_train, y_train)
        thresholds = 0.5 if threshold_method == "None" and len(np.unique(y_train)) == 2 else None
        y_pred, y_score = fitted.predict(X_test), fitted.predict_proba(X_test)
    return (fitted if sampler is None else fitted["classifier"]), y_pred, y_score, thresholds


def per_group_metric_rows(group_by, groups, folds, y_test, y_pred, y_score):
    """Rows of the per-group table as strings: header, one row per held-out group,
    and the mean ± SD (sample) of each score across folds.

    The exported script prints the same rows, so this is the parity contract.
    """
    y_test, y_pred, y_score = np.asarray(y_test), np.asarray(y_pred), np.asarray(y_score)
    classes = np.unique(y_test)

    def scores(rows):
        metrics = calculate_metrics(y_test[rows], y_pred[rows])
        return metrics["accuracy"], metrics["balanced_accuracy"], _auc(y_test[rows], y_score[rows], classes)

    def split(labels):
        labels = np.asarray(labels)
        return [(value, np.flatnonzero(labels == value)) for value in np.unique(labels)]

    rows = [[str(group_by), "N", "Accuracy", "Balanced Accuracy", "AUC"]]
    for group, rows_of_group in split(groups):
        rows.append([str(group), str(len(rows_of_group)), *(f"{v:.4f}" for v in scores(rows_of_group))])
    per_fold = np.array([scores(rows_of_fold) for _, rows_of_fold in split(folds)])
    rows.append([f"Mean ± SD across {len(per_fold)} folds", f"{len(y_test) / len(per_fold):.2f}",
                 *(f"{np.mean(values):.4f} ± {np.std(values, ddof=1):.4f}" for values in per_fold.T)])
    return rows


def fold_plot_inputs(result, fold=None):
    """What the plots draw: (y_test, y_pred, y_score, metrics, threshold_values, classifier)
    for every fold pooled (fold=None) or for one fold's held-out rows and its own model.

    Every fold pooled keeps the labels each fold gave with its own threshold. No threshold is
    picked again on the held-out rows (the user's decision), so the matrix and the marked points
    agree with the Per-Class table.
    """
    if fold is None:
        return (result["y_test"], result["y_pred"], result["y_score"], result["metrics"],
                result["threshold_values"], result["classifier"])
    rows = result["folds"] == fold
    detail = result["fold_details"][fold]
    y_test, y_pred = np.asarray(result["y_test"])[rows], np.asarray(result["y_pred"])[rows]
    importances = detail["feature_importances"]
    return (y_test, y_pred, np.asarray(result["y_score"])[rows], calculate_metrics(y_test, y_pred),
            detail["threshold_values"],
            None if importances is None else SimpleNamespace(feature_importances_=importances))


def run_classification(df, method, splits, sampling_method, class_weight, threshold_method,
                       classifier_params=None, random_state=42, group_by=None, n_folds=None):
    """Fit and score a classifier on df (features..., [group_by], class label last).

    Without group_by: one stratified random split of rows, sized by splits.
    With group_by: every group is held out once (one fold per group, or n_folds
    stratified group folds) and the scores pool all held-out predictions.
    """
    if group_by:
        X, y = df.iloc[:, :-1].drop(columns=group_by), df.iloc[:, -1]
        groups = df[group_by].to_numpy()
        classes = set(y)
        # A held-out group without every class cannot score every class.
        for group, labels in y.groupby(groups):
            if set(labels) != classes:
                missing = ", ".join(map(str, sorted(classes - set(labels))))
                return f"Every {group_by} must contain every class: {group} has no {missing}", None
        n_groups = len(np.unique(groups))
        if n_groups < 2:
            return f"Splitting by {group_by} needs at least 2 groups", None
        if n_folds is None or n_folds >= n_groups:
            outer = LeaveOneGroupOut()
        else:
            outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        group_folds = list(outer.split(X, y, groups))
    else:
        error_msg, X_train, X_test, y_train, y_test = prepare_data(df, splits, random_state)
        if error_msg:
            return error_msg, None
    if class_weight == "Balanced":
        class_weight = 'balanced'
    else:
        class_weight = None
    try:
        classifier = _build_classifier(method, class_weight, classifier_params, random_state)
    except Exception as e:
        return f"Error creating {method} model: {e}", None

    per_group = folds = fold_details = None
    try:
        if not group_by:
            classifier, y_pred, y_score, threshold_values = _fit_predict(
                classifier, threshold_method, sampling_method, X_train, y_train, X_test, random_state)
        else:
            # shortcut: outer folds run one after another; parallelise them if many-group datasets get slow
            parts = []
            for fold, (train_idx, test_idx) in enumerate(group_folds):
                if threshold_method != "None" and len(np.unique(groups[train_idx])) < 2:
                    # With two values every fold trains on one, so more folds is no way out.
                    # The message goes from the split, to what it leaves a model, to why tuning needs more.
                    why = (f"Threshold tuning needs at least 2 {group_by} values there: it trains on some and "
                           "chooses the threshold on the others. ")
                    if n_groups == 2:
                        return (f"Threshold tuning cannot run with this split. Splitting by {group_by} gives "
                                f"2 folds, one for each of its 2 values, so each model trains on only 1 "
                                f'{group_by} value. {why}To fix this, set "Threshold tuning based on" to '
                                'None, or set "Split train/test by" to None (random rows) or to a column '
                                "with 3 or more values"), None
                    return (f"Threshold tuning cannot run with {n_folds} folds. Splitting the {n_groups} "
                            f"{group_by} values into {n_folds} folds leaves one model only 1 {group_by} value "
                            f'to train on. {why}To fix this, set Folds to {n_groups}, or set "Threshold '
                            'tuning based on" to None'), None
                model, fold_pred, fold_score, fold_threshold = _fit_predict(
                    clone(classifier), threshold_method, sampling_method, X.iloc[train_idx],
                    y.iloc[train_idx], X.iloc[test_idx], random_state, groups[train_idx])
                parts.append((test_idx, fold_pred, fold_score, getattr(model, "feature_importances_", None),
                              fold_threshold))
            test_idxs, preds, scores, importances, thresholds = zip(*parts)
            order = np.concatenate(test_idxs)
            X_train, y_train = X, y
            X_test, y_test = X.iloc[order], y.iloc[order]
            y_pred, y_score = np.concatenate(preds), np.vstack(scores)
            # Each fold tunes its own threshold, so no single value describes the pooled ROC.
            threshold_values = None
            classifier = (None if importances[0] is None
                          else SimpleNamespace(feature_importances_=np.mean(importances, axis=0)))
            folds = np.concatenate([np.full(len(test_idx), fold) for fold, test_idx in enumerate(test_idxs)])
            fold_details = [{"held_out": ", ".join(map(str, np.unique(groups[test_idx]))),
                             "threshold_values": threshold, "feature_importances": importance}
                            for test_idx, threshold, importance in zip(test_idxs, thresholds, importances)]
            per_group = per_group_metric_rows(group_by, groups[order], folds, y_test, y_pred, y_score)
    except Exception as e:
        return f"Error training {method}: {e}", None

    metrics = calculate_metrics(y_test, y_pred)
    
    return "", {
        'classifier': classifier,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'y_pred': y_pred,
        'y_score': y_score,
        'metrics': metrics,
        'threshold_values': threshold_values,
        'per_group': per_group,
        'folds': folds,
        'fold_details': fold_details,
    }
