import hashlib
from itertools import combinations

import pandas as pd
import streamlit as st

from src.column_roles import code_span
from src.emojis import happy_emoji, sad_emoji
from src.vis.plot_defaults import DEFAULT_AXIS_LABEL_FONT_SIZE, DEFAULT_LEGEND_FONT_SIZE
from src.widgets.analysis_widget_state import (
    categorical_default,
    control_default,
    number_input_default,
    preserve_analysis_controls,
)
from src.widgets.visualization_widgets import plot_config_widget

CLASSIFIER_OPTIONS = ["Random Forest", "Gradient Boosting", "SVM", "Logistic Regression"]


def _classifier_prefix(classifier):
    return f"clf_{classifier.lower().replace(' ', '_')}"


def _pair():
    """Two slots side by side that wrap one under the other when the expander is narrow;
    st.columns would squeeze both and break their labels mid-word."""
    row = st.container(horizontal=True)
    return row.container(), row.container()


def _random_forest_hyperparams_widget(prefix, main, advanced):
    params = {}
    with main:
        params["n_estimators"] = st.slider("n_estimators", min_value=50, max_value=1000, value=control_default(st.session_state, f"{prefix}_n_estimators", 100), step=50, key=f"{prefix}_n_estimators")
        max_depth_raw = st.number_input("max_depth (0=None)", min_value=0, value=number_input_default(st.session_state, f"{prefix}_max_depth", 0), step=1, key=f"{prefix}_max_depth")
        params["max_depth"] = None if max_depth_raw == 0 else int(max_depth_raw)

    with advanced.expander("Advanced Classifier Hyperparameters", expanded=False):
        adv1_col1, adv1_col2 = _pair()
        with adv1_col1:
            params["min_samples_split"] = st.number_input("min_samples_split", min_value=2, value=number_input_default(st.session_state, f"{prefix}_min_samples_split", 2), step=1, key=f"{prefix}_min_samples_split")
        with adv1_col2:
            params["min_samples_leaf"] = st.number_input("min_samples_leaf", min_value=1, value=number_input_default(st.session_state, f"{prefix}_min_samples_leaf", 1), step=1, key=f"{prefix}_min_samples_leaf")

        adv2_col1, _ = _pair()
        with adv2_col1:
            max_features_option = st.selectbox("max_features", ["sqrt", "log2", "None"], key=f"{prefix}_max_features")
            params["max_features"] = None if max_features_option == "None" else max_features_option

    return params


def _gradient_boosting_hyperparams_widget(prefix, main, advanced):
    params = {}
    with main:
        params["n_estimators"] = st.slider("n_estimators", min_value=50, max_value=1000, value=control_default(st.session_state, f"{prefix}_n_estimators", 100), step=50, key=f"{prefix}_n_estimators")
        params["learning_rate"] = st.number_input("learning_rate", min_value=0.01, max_value=2.0, value=number_input_default(st.session_state, f"{prefix}_learning_rate", 0.1), step=0.01, format="%.2f", key=f"{prefix}_learning_rate")

    with advanced.expander("Advanced Classifier Hyperparameters", expanded=False):
        adv1_col1, adv1_col2 = _pair()
        with adv1_col1:
            params["max_depth"] = st.number_input("max_depth", min_value=1, value=number_input_default(st.session_state, f"{prefix}_max_depth", 3), step=1, key=f"{prefix}_max_depth")
        with adv1_col2:
            params["subsample"] = st.slider("subsample", min_value=0.1, max_value=1.0, value=control_default(st.session_state, f"{prefix}_subsample", 1.0), step=0.05, key=f"{prefix}_subsample")

    return params


def _svm_hyperparams_widget(prefix, main, advanced):
    params = {}
    with main:
        params["kernel"] = st.selectbox("kernel", ["linear", "rbf", "poly", "sigmoid"], key=f"{prefix}_kernel")
        c_options = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
        params["C"] = st.select_slider(
            "C",
            options=c_options,
            value=control_default(st.session_state, f"{prefix}_C", 1.0),
            help="SVM regularization coefficient. Higher C = weaker regularization (fits training data more closely); lower C = stronger regularization.",
            key=f"{prefix}_C",
        )

    with advanced.expander("Advanced Classifier Hyperparameters", expanded=False):
        adv1_col1, adv1_col2 = _pair()
        with adv1_col1:
            gamma_mode = st.selectbox("gamma", ["scale", "auto", "custom"], key=f"{prefix}_gamma_mode")
            if gamma_mode == "custom":
                params["gamma"] = st.number_input("gamma value", min_value=1e-06, max_value=10.0, value=number_input_default(st.session_state, f"{prefix}_gamma_value", 0.1), step=0.01, format="%.4f", key=f"{prefix}_gamma_value")
            else:
                params["gamma"] = gamma_mode
        with adv1_col2:
            params["tol"] = st.number_input("tol", min_value=1e-05, max_value=0.1, value=number_input_default(st.session_state, f"{prefix}_tol", 0.001), step=1e-04, format="%.4f", key=f"{prefix}_tol")

        if params["kernel"] == "poly":
            adv2_col1, adv2_col2 = _pair()
            with adv2_col1:
                params["degree"] = st.number_input("degree", min_value=2, max_value=8, value=number_input_default(st.session_state, f"{prefix}_degree", 3), step=1, key=f"{prefix}_degree")
            with adv2_col2:
                params["coef0"] = st.number_input("coef0", min_value=-5.0, max_value=5.0, value=number_input_default(st.session_state, f"{prefix}_coef0", 0.0), step=0.1, key=f"{prefix}_coef0")
        elif params["kernel"] == "sigmoid":
            adv2_col1, _ = _pair()
            with adv2_col1:
                params["coef0"] = st.number_input("coef0", min_value=-5.0, max_value=5.0, value=number_input_default(st.session_state, f"{prefix}_coef0", 0.0), step=0.1, key=f"{prefix}_coef0")

    return params


def _logistic_hyperparams_widget(prefix, main, advanced):
    params = {}
    regularization_options_by_solver = {
        "lbfgs": ["l2", "none"],
        "liblinear": ["l1", "l2"],
        "newton-cg": ["l2", "none"],
        "newton-cholesky": ["l2", "none"],
        "sag": ["l2", "none"],
        "saga": ["l1", "l2", "elasticnet", "none"],
    }

    with main:
        params["solver"] = st.selectbox("solver", ["lbfgs", "liblinear", "newton-cg", "newton-cholesky", "sag", "saga"], key=f"{prefix}_solver")
        c_options = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
        params["C"] = st.select_slider(
            "C",
            options=c_options,
            value=control_default(st.session_state, f"{prefix}_C", 1.0),
            help="Inverse regularization strength in Logistic Regression. Higher C = weaker regularization; lower C = stronger regularization.",
            key=f"{prefix}_C",
        )

    with advanced.expander("Advanced Classifier Hyperparameters", expanded=False):
        adv1_col1, adv1_col2 = _pair()
        with adv1_col1:
            params["max_iter"] = st.number_input("max_iter", min_value=100, max_value=50000, value=number_input_default(st.session_state, f"{prefix}_max_iter", 10000), step=100, key=f"{prefix}_max_iter")
        with adv1_col2:
            params["tol"] = st.number_input("tol", min_value=1e-06, max_value=0.1, value=number_input_default(st.session_state, f"{prefix}_tol", 1e-04), step=1e-04, format="%.5f", key=f"{prefix}_tol")

        adv3_col1, adv3_col2 = _pair()
        with adv3_col1:
            regularization_options = regularization_options_by_solver[params["solver"]]
            default_regularization = "l2" if "l2" in regularization_options else regularization_options[0]
            regularization_key = f"{prefix}_regularization"
            if regularization_key in st.session_state and st.session_state[regularization_key] not in regularization_options:
                st.session_state[regularization_key] = default_regularization
            regularization = st.selectbox(
                "regularization",
                regularization_options,
                index=control_default(st.session_state, regularization_key, regularization_options.index(default_regularization)),
                key=regularization_key,
            )
            params["regularization"] = regularization
        with adv3_col2:
            params["fit_intercept"] = st.checkbox("fit_intercept", value=control_default(st.session_state, f"{prefix}_fit_intercept", True), key=f"{prefix}_fit_intercept")

        if params["solver"] == "saga" and params["regularization"] == "elasticnet":
            adv4_col1, _ = _pair()
            with adv4_col1:
                params["l1_ratio"] = st.slider("l1_ratio", min_value=0.0, max_value=1.0, value=control_default(st.session_state, f"{prefix}_l1_ratio", 0.5), step=0.05, key=f"{prefix}_l1_ratio")

    return params


def classifier_hyperparams_widget(classifier, main=None, advanced=None):
    """main holds the two key settings, one per row; advanced holds the expander."""
    main = st.container() if main is None else main
    advanced = st.container() if advanced is None else advanced
    prefix = _classifier_prefix(classifier)
    if classifier == "Random Forest":
        return _random_forest_hyperparams_widget(prefix, main, advanced)
    if classifier == "Gradient Boosting":
        return _gradient_boosting_hyperparams_widget(prefix, main, advanced)
    if classifier == "SVM":
        return _svm_hyperparams_widget(prefix, main, advanced)
    return _logistic_hyperparams_widget(prefix, main, advanced)


def fold_size(n_groups, n_folds):
    """Groups per fold, e.g. "2", or "7–8" when they do not divide evenly."""
    small, extra = divmod(n_groups, n_folds)
    return f"{small}" if not extra else f"{small}–{small + 1}"


def folds_help(n_groups, split_by, n_folds):
    """Say what the chosen folds do, in the data's own numbers."""
    size = fold_size(n_groups, n_folds)
    others = "the other fold" if n_folds == 2 else f"the other {n_folds - 1}"
    text = (f"Splits the {n_groups} {split_by} values into {n_folds} folds of {size}. "
            f"Trains {n_folds} models, each tested on one fold and trained on {others}.")
    if n_folds < n_groups:
        text += f"\n\nSet Folds to {n_groups} to test one {split_by} at a time."
    return text


def columns_holding_every_class(labelled, candidates):
    """Candidate columns with 2+ values where every value holds every class in
    labelled["classes"], so each held-out group can be scored on every class."""
    n_classes = labelled["classes"].nunique()
    return [column for column in candidates
            if labelled[column].nunique() > 1
            and labelled.groupby(column)["classes"].nunique().eq(n_classes).all()]


def classifier_options_widget(df, categorical_cols, selected_features, classifier,
                              cut_from=None):
    available_categories = [category for category in categorical_cols if category in df.columns and df[category].nunique() > 1]
    # The split controls show only for a valid class choice, and train size and folds
    # take turns in one slot; keep each value while its widget is hidden.
    preserve_analysis_controls(st.session_state, (
        "analysis_control_split_by", "analysis_control_train_size", "analysis_control_n_folds"))

    choices = st.container()
    with choices:
        # Left column as wide as a numerical filter's feature box: its [1, 0.5, 1, 0.5] row
        # with 16px gaps gives W/3 - 12px, and [1, 2] gives W/3 - gap/2.
        by_col, way_col = st.columns([1, 2], gap=24)
        split_col, size_col = st.columns([1, 2], gap=24)
    # Rendered before the early returns below so their values survive them, but shown
    # below the class and split choices.
    with st.expander("Class imbalance: sampling, class weight, threshold tuning", expanded=False):
        col2, col3, col4 = st.columns(3)
    with by_col:
        if len(available_categories) > 0:
            classify_by_options = st.multiselect(
                "Classify by", available_categories,
                default=control_default(st.session_state, "classify_by_multiselect",
                                        categorical_default(available_categories)),
                key="classify_by_multiselect",
                select_all=False,
            )
        else:
            classify_by_options = []
    with col2:
        sampling_method = st.selectbox("Sampling method", ["None", "Undersampling", "Oversampling"], key="analysis_control_sampling", help="Undersampling: Randomly remove samples from the majority class. Oversampling: Randomly duplicate samples from the minority class.")

    with col3:
        # Hide class_weight option for Gradient Boosting (not supported)
        if classifier != "Gradient Boosting":
            class_weight = st.selectbox("Class weight", ["None", "Balanced"], key="analysis_control_class_weight", help="Balanced: Assign weights to each class when calculating the loss function. The weights are inversely proportional to the number of samples in each class.")
        else:
            # Set to None for Gradient Boosting (not supported by sklearn)
            class_weight = "None"
            st.caption("Class weight not available for Gradient Boosting")
    with col4:
        threshold_method = st.selectbox("Threshold tuning based on", ["None", "Balanced Accuracy", "F1 Score"], key="analysis_control_threshold_method")

    if len(available_categories) == 0:
        return f"No categorical feature available for classification. Classification requires a categorical column with at least two distinct values {sad_emoji}.", None, None, None, None, None, None, None
    if len(classify_by_options) == 0:
        return f"Please select at least one category for classification. {sad_emoji}", None, None, None, None, None, None, None
    # cut_from maps a created band column to the feature it was cut from. With that
    # feature among the inputs the model reads the class off it, and the score means nothing.
    for column in classify_by_options:
        source = (cut_from or {}).get(column)
        if source in selected_features:
            return (f"{code_span(column)} holds ranges of {code_span(source)}, so {code_span(source)} predicts "
                    f"it by construction. Remove {code_span(source)} from the features, or classify by "
                    f"another column {sad_emoji}."), None, None, None, None, None, None, None

    df = df.copy()
    df['classes'] = df[classify_by_options].agg('::'.join, axis=1)
    classes = df['classes'].unique()
    if len(classes) <= 1:
        return f"No more than one class available for classification {sad_emoji}.", None, None, None, None, None, None, None
    elif len(selected_features) == 0:
        return f"Please select features. {sad_emoji}", None, None, None, None, None, None, None
    else: 
        max_combinations = 2000  # Reasonable limit for UI performance
        total_combinations = 2 ** len(classes) - 1  # Total possible non-empty combinations
        
        if total_combinations > max_combinations:
            return f"Too many classes ({len(classes)}) would generate {total_combinations:,} combinations, which exceeds the limit of {max_combinations:,}. Please reduce the number of classes or group some categories together {sad_emoji}.", None, None, None, None, None, None, None
        
        classification_options = []
        for i in range(len(classes)+1, 1, -1):
            classification_option = list(combinations(classes, i))
            classification_options.extend(classification_option)

        # Offer one-vs-rest choices only when there are more than two classes.
        if len(classes) > 2:
            for cls in classes:
                classification_options.append([cls, "the rest"])
        classification_options.reverse()
        classification_options_text= [" VS ".join(c) for c in classification_options]
        with way_col:
            selected_option_text = st.selectbox("Select a way to classify", classification_options_text, key="analysis_control_class_combination")
        selected_option = classification_options[classification_options_text.index(selected_option_text)]

        if "the rest" in selected_option:
            df_classify = df[selected_features+['classes']]
            df_classify.loc[:,'classes'] = df_classify['classes'].apply(lambda x: x if x == selected_option[0] else "the rest")
        else:
            df_classify = df[df['classes'].isin(selected_option)][selected_features+['classes']]
        
        if "the rest" in selected_option:
            the_rest = [cls for cls in classes if cls != selected_option[0]]
            selected_option_text = f"{selected_option[0]} VS {', '.join(the_rest)}"

        split_options = ["None"] + columns_holding_every_class(
            df.loc[df_classify.index, available_categories].assign(classes=df_classify["classes"]),
            available_categories)
        if st.session_state.get("analysis_control_split_by", "None") not in split_options:
            st.session_state["analysis_control_split_by"] = "None"
        with split_col:
            split_by = st.selectbox(
                "Split train/test by", split_options, key="analysis_control_split_by",
                format_func=lambda option: "None (random rows)" if option == "None" else option,
                help="**None:** rows are split at random.\n\n"
                     "**A column, e.g. patient_id:** each patient is entirely in training or "
                     "entirely in testing, so the score reflects unseen patients. "
                     "Only columns where every value has all classes are listed.")
        n_folds = None
        if split_by != "None":
            # Each fold trains on all groups but the held-out ones, so train size has no say.
            splits = st.session_state.get("analysis_control_train_size", 0.7)
            n_groups = df.loc[df_classify.index, split_by].nunique()
            # Folds default to one per value of the chosen column; a count set for another column starts over.
            if st.session_state.get("_n_folds_split_by", split_by) != split_by:
                st.session_state.pop("analysis_control_n_folds", None)
            st.session_state["_n_folds_split_by"] = split_by
            if st.session_state.get("analysis_control_n_folds", 0) > n_groups:
                st.session_state["analysis_control_n_folds"] = n_groups
            # The help names the folds in use, so it reads the value before the box renders.
            chosen_folds = st.session_state.get("analysis_control_n_folds", n_groups)
            with size_col:
                n_folds = int(st.number_input(
                    "Folds", min_value=2, max_value=n_groups,
                    value=number_input_default(st.session_state, "analysis_control_n_folds", n_groups),
                    step=1, key="analysis_control_n_folds",
                    help=folds_help(n_groups, split_by, chosen_folds)))
            df_classify = df.loc[df_classify.index, selected_features + [split_by]].assign(
                classes=df_classify["classes"])
            if n_folds == n_groups:
                split_text = (f"testing one {split_by} at a time with a model trained on the "
                              f"other {n_groups - 1} ({n_folds} folds)")
            else:
                split_text = (f"testing {fold_size(n_groups, n_folds)} {split_by} values at a time "
                              f"with a model trained on the rest ({n_folds} folds)")
        else:
            with size_col:
                splits = st.slider("Train size (proportion of training data)", 0.5, 0.9, control_default(st.session_state, "analysis_control_train_size", 0.7), 0.1, key="analysis_control_train_size")
            split_text = f"trained on {int(splits*100)}% of the data"
        st.write(f"Running {classifier} to classify between: {code_span(selected_option_text)}, {split_text} {happy_emoji}.")
        return "", df_classify, sampling_method, class_weight, threshold_method, splits, (None if split_by == "None" else split_by), n_folds
    
def classification_result(state, df_classify, method, splits, sampling_method, class_weight,
                          threshold_method, classifier_params, group_by=None, n_folds=None):
    """run_classification's result, refitted only when the data or a setting changes.

    The page reruns on every interaction; without this a rerun that changes nothing
    retrains the model (16 s to 113 s at 1M rows). One fit is kept per session.
    """
    # Row hashes in order, not their sum: the train/test split depends on row order.
    rows = hashlib.blake2b(pd.util.hash_pandas_object(df_classify, index=False).to_numpy().tobytes(),
                           digest_size=16).hexdigest()
    key = (rows, df_classify.shape, tuple(df_classify.columns), method, splits, sampling_method,
           class_weight, threshold_method, repr(sorted((classifier_params or {}).items())),
           group_by, n_folds)
    memo = state.get("_classification_memo")
    if not memo or memo[0] != key:
        from src.classify import run_classification

        memo = state["_classification_memo"] = (key, run_classification(
            df_classify, method, splits, sampling_method, class_weight, threshold_method,
            classifier_params=classifier_params, random_state=42, group_by=group_by, n_folds=n_folds))
    return memo[1]


def classification_plot_widget(results, classification_method, threshold_method):
    # The controls can render without initializing classifiers or Matplotlib.
    import matplotlib.pyplot as plt

    from src.classify import (
        create_overall_metrics_table,
        create_per_class_metrics_table,
        fold_plot_inputs,
        plot_confusion_matrix,
        plot_feature_importance,
        plot_roc_curve,
    )

    def show(fig):
        # Named here because the crop ignores the part of an axis title that is wider than its plot.
        st.pyplot(fig, bbox_extra_artists=[fig.axes[0].xaxis.label, fig.axes[0].yaxis.label])
        plt.close(fig)   # pyplot keeps every figure it made until closed, across reruns

    # A small chevron folds the tables away. Not an expander: the "Results by" expander
    # below sits inside, and Streamlit does not allow nesting them.
    shown = st.session_state.setdefault("performance_metrics_open", True)
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.subheader("📈 Performance Metrics", width="content")
        st.button(":material/expand_less:" if shown else ":material/expand_more:", type="tertiary",
                  key="performance_metrics_toggle", help="Hide the tables" if shown else "Show the tables",
                  on_click=lambda: st.session_state.update(
                      performance_metrics_open=not st.session_state["performance_metrics_open"]))

    if shown:
        # Overall at the left edge, Per-Class at the right; never wraps below, and Per-Class
        # scrolls inside its box when the row is too narrow (Streamlit's content-width boxes
        # do not shrink by default). HTML, not Markdown, so class values stay literal.
        st.html("<style>.st-key-metrics_tables > div:last-child{flex-shrink:1;min-width:0}</style>")
        with st.container(horizontal=True, wrap=False, horizontal_alignment="distribute",
                          gap="small", key="metrics_tables"):
            with st.container(width="content"):
                st.markdown("**Overall Metrics**")
                st.html(create_overall_metrics_table(results))
            with st.container(width="content"):
                st.markdown("**Per-Class Metrics**")
                st.html(create_per_class_metrics_table(results['metrics'], threshold_method))
        if results.get("folds") is not None:
            st.caption("Mean ± SD across folds. The AUC in this table is the average of each fold's AUC. With "
                       "all folds plotted, the AUC in the ROC plot is calculated once, from all held-out rows "
                       "together, so the two numbers can differ.")
        if results.get("per_group"):
            header, *rows = results["per_group"]
            # Named after the split column, so it is not mistaken for the Per-Class table.
            with st.expander(f"Results by {header[0]}", expanded=False):
                st.dataframe(pd.DataFrame(rows, columns=header), hide_index=True)

    st.markdown("---")  # Divider between tables and plot controls

    fold = None
    details = results.get("fold_details")
    if details:
        if (st.session_state.get("classification_plot_fold") or 0) >= len(details):
            st.session_state["classification_plot_fold"] = None   # a fold of an earlier, larger split
        # One row: the fold picker, then the two font sizes in equal thirds.
        picker_col, fonts_col = st.columns([1, 2])
        with picker_col:
            fold = st.selectbox(
                "Fold to plot", [None, *range(len(details))], key="classification_plot_fold",
                format_func=lambda k: "All folds" if k is None else f"Fold {k + 1}: {details[k]['held_out']}",
                # Two spaces before a newline break the line without the empty line a new paragraph adds.
                help="**All folds:** the plots use every held-out row. The thick ROC curve is all rows "
                     "together, and each thin curve is one fold.  \n"
                     "**One fold:** the plots use only that fold's held-out rows, with its own model and "
                     "threshold.  \n"
                     "**With threshold tuning:** each fold uses its own threshold, so the marked point "
                     "can sit off the thick curve.")
        with fonts_col:
            plot_config_widget(point_based=False)
    else:
        plot_config_widget(point_based=False)
    y_test, y_pred, y_score, plot_metrics, threshold_value, model = fold_plot_inputs(results, fold)

    axis_label_size = st.session_state.get("plot_axis_label_size", DEFAULT_AXIS_LABEL_FONT_SIZE)
    legend_size = st.session_state.get("plot_legend_size", DEFAULT_LEGEND_FONT_SIZE)

    cols = st.columns(2)
    with cols[0]:
        show(plot_roc_curve(y_test, y_score, axis_label_size=axis_label_size,
                            legend_size=legend_size, metrics=plot_metrics, threshold_value=threshold_value,
                            folds=results.get("folds") if fold is None else None))
    with cols[1]:
        show(plot_confusion_matrix(y_test, y_pred, axis_label_size=axis_label_size, legend_size=legend_size))

    if classification_method in ["Random Forest", "Gradient Boosting"]:
        show(plot_feature_importance(model, results['X_train'].columns,
                                     axis_label_size=axis_label_size))
    st.markdown("---")
