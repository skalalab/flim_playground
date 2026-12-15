import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.base import clone
from sklearn.metrics import (
    get_scorer, balanced_accuracy_score, f1_score,
    accuracy_score
)
from scipy.optimize import minimize
from copy import deepcopy


class TunedThresholdClassifierCV:
    """Tune binary or multi-class probability thresholds using cached CV predictions.

    Multi-class thresholds are optimized together. ``estimator`` must implement
    predict_proba. ``scoring`` 'balanced_accuracy' and 'f1_macro' select those metrics;
    other accepted sklearn scorers use accuracy for threshold optimization. ``cv`` is a
    number of stratified folds or an object implementing split(X, y). CV folds are fitted
    sequentially.
    """

    def __init__(self, estimator, scoring='balanced_accuracy', cv=5, random_state=None):
        self.estimator = estimator
        self.scoring = scoring
        self.cv = cv
        self.random_state = random_state
        self.best_threshold_ = None
        self.best_thresholds_ = None  # For multi-class
        self.classes_ = None
        self.n_classes_ = None
        self.scorer_ = None
        self._score_func = None  # Direct metric function for scoring
        self._original_estimator = None  # Store original unfitted estimator

    def _predict_with_thresholds(self, y_proba, thresholds):
        """Class labels from ``y_proba`` (n_samples, n_classes).

        ``thresholds`` holds one value for binary problems and one per class otherwise.
        """
        y_proba = np.asarray(y_proba)
        thresholds = np.asarray(thresholds)

        if self.n_classes_ == 2:
            y_pred = (y_proba[:, 1] >= thresholds[0]).astype(int)
            y_pred = self.classes_[y_pred]
        else:
            # Multi-class: divide each class probability by its threshold and take the
            # argmax, so the thresholds move all class boundaries at once. The epsilon
            # guards against a zero threshold.
            epsilon = 1e-10
            normalized_proba = y_proba / (thresholds + epsilon)
            y_pred = np.argmax(normalized_proba, axis=1)
            y_pred = self.classes_[y_pred]

        return y_pred

    def _objective_function(self, thresholds, X, y, cv_splits, cached_probas):
        """Return the negative mean validation score using cached fold probabilities.

        ``cached_probas`` holds one probability array per (train_idx, test_idx) pair of
        ``cv_splits``. ``X`` is unused; it stays in the optimizer's call signature.
        """
        thresholds = np.clip(thresholds, 0.0, 1.0)

        scores = []

        # The probability model is fixed, so scoring a threshold vector only re-applies
        # thresholds to the cached per-fold probabilities; no model is refitted.
        for i, (train_idx, val_idx) in enumerate(cv_splits):
            y_val_cv = y[val_idx]
            y_proba_val = cached_probas[i]

            y_pred_val = self._predict_with_thresholds(y_proba_val, thresholds)

            if self._score_func is not None:
                score = self._score_func(y_val_cv, y_pred_val)
            else:
                score = accuracy_score(y_val_cv, y_pred_val)
            scores.append(score)

        return -np.mean(scores)

    def fit(self, X, y, groups=None):
        """Fit the classifier and tune thresholds using cross-validation; return self.

        ``groups`` gives each row's group (e.g. patient). When given, each fold holds out
        whole groups, so tuning never scores a group the fold model saw.
        """
        X = np.asarray(X)
        y = np.asarray(y)

        # Store the original unfitted estimator for cloning in CV
        self._original_estimator = clone(self.estimator)

        # Fit the base classifier on all data (for final predictions)
        self.estimator.fit(X, y)

        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)

        self.scorer_ = get_scorer(self.scoring)
        # Map common scoring strings to metric functions for direct calls
        scoring_to_func = {
            'balanced_accuracy': balanced_accuracy_score,
            'f1_macro': lambda y_true, y_pred: f1_score(y_true, y_pred, average='macro'),
        }
        scoring_str = self.scoring if isinstance(self.scoring, str) else str(self.scoring)
        self._score_func = scoring_to_func.get(scoring_str, None)

        if groups is not None:
            cv = StratifiedGroupKFold(n_splits=min(self.cv, len(np.unique(groups))),
                                      shuffle=True, random_state=self.random_state)
        elif isinstance(self.cv, int):
            cv = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        else:
            cv = self.cv

        cv_splits = list(cv.split(X, y, groups))

        # Fit once per CV fold and cache the validation probabilities: threshold
        # optimization below changes only the thresholds, never the probability model.
        cached_probas = []
        for train_idx, val_idx in cv_splits:
            X_train_cv, X_val_cv = X[train_idx], X[val_idx]
            y_train_cv = y[train_idx]

            try:
                estimator_copy = clone(self._original_estimator)
            except Exception:
                try:
                    estimator_copy = clone(self.estimator)
                except Exception:
                    estimator_copy = deepcopy(self._original_estimator if self._original_estimator is not None else self.estimator)
            estimator_copy.fit(X_train_cv, y_train_cv)

            y_proba_val = estimator_copy.predict_proba(X_val_cv)
            cached_probas.append(y_proba_val)

        if self.n_classes_ == 2:
            initial_threshold = np.array([0.5])
        else:
            initial_threshold = np.full(self.n_classes_, 1.0 / self.n_classes_)

        # First evaluate the initial threshold to ensure the objective function works
        try:
            initial_score = -self._objective_function(initial_threshold, X, y, cv_splits, cached_probas=cached_probas)
        except Exception:
            if self.n_classes_ == 2:
                self.best_threshold_ = 0.5
            else:
                self.best_thresholds_ = np.full(self.n_classes_, 1.0 / self.n_classes_)
            return self

        # Nelder-Mead optimizes thresholds without gradients.
        best_score = initial_score
        best_thresholds = initial_threshold.copy()

        try:
            result = minimize(
                self._objective_function,
                initial_threshold,
                args=(X, y, cv_splits, cached_probas),
                method='Nelder-Mead',
                options={'maxiter': 50, 'xatol': 1e-3, 'fatol': 1e-3} 
            )
            if result.success:
                score_result = -result.fun
                if score_result > best_score:
                    best_score = score_result
                    best_thresholds = np.clip(result.x, 0.0, 1.0)
        except Exception:
            pass

        best_thresholds = np.clip(best_thresholds, 0.0, 1.0)

        if self.n_classes_ == 2:
            self.best_threshold_ = float(best_thresholds[0])
        else:
            self.best_thresholds_ = best_thresholds

        return self

    def predict(self, X):
        """Predict class labels using tuned thresholds."""
        if self.best_threshold_ is None and self.best_thresholds_ is None:
            raise ValueError("Classifier has not been fitted yet. Call fit() first.")

        # Convert to numpy array to avoid feature name warnings (consistent with fit)
        X = np.asarray(X)
        y_proba = self.estimator.predict_proba(X)

        if self.n_classes_ == 2:
            thresholds = np.array([self.best_threshold_])
        else:
            thresholds = self.best_thresholds_

        return self._predict_with_thresholds(y_proba, thresholds)

    def predict_proba(self, X):
        """Predict class probabilities, shape (n_samples, n_classes)."""
        # Convert to numpy array to avoid feature name warnings (consistent with fit)
        X = np.asarray(X)
        return self.estimator.predict_proba(X)
