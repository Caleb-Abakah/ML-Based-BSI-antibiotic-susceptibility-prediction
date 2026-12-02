"""
Phase 14 — Threshold Selection
Project: BSI ML Modelling Pipeline

Inputs:
- BSI_Modelling_Cohorts.xlsx
- BSI_Locked_Splits.xlsx
- BSI_Hyperparameter_Tuning.xlsx

Output:
- BSI_Threshold_Selection.xlsx

Purpose:
1. Rebuild the tuned LR/RF/XGBoost models using Phase 13 best parameters.
2. Generate group-aware 5-fold OOF probabilities on the training data.
3. Select a provisional clinical threshold using training/CV information only.
4. Evaluate locked test data only after threshold selection.
5. For cohorts with test minority <10, use nested OOF thresholding as the
   primary evaluation framework, consistent with the frozen pipeline.

IMPORTANT:
The frozen protocol specifies the threshold-selection priorities but does not
prescribe an exact mathematical threshold rule. This implementation makes the
rule explicit and auditable:

- Candidate thresholds: 0.01 through 0.99.
- Exclude degenerate thresholds that predict only one class.
- Require susceptible-isolate specificity >= 0.50 for the primary rule.
- Primary objective: maximize sensitivity for NS (minimize false-susceptible).
- Tie-break 1: maximize specificity.
- Tie-break 2: maximize F1.
- Final tie-break: choose the threshold closest to 0.50.
- If no candidate reaches the 0.50 specificity floor, use pre-specified
  Youden's J fallback and flag the result.
- Sensitivity-analysis floors: 0.33 and 0.67.

This is an implementation decision/amendment for Phase 14 and should be retained
in the methods documentation. The 0.50 primary specificity floor is fixed before
locked-test evaluation; 0.33 and 0.67 are pre-specified sensitivity analyses.
"""

from pathlib import Path
import ast
import importlib.util
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score, confusion_matrix,
    f1_score, accuracy_score, precision_score, recall_score, brier_score_loss
)

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

RANDOM_STATE = 42
N_SPLITS = 5
THRESHOLD_GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)
PRIMARY_SPECIFICITY_FLOOR = 0.50
SENSITIVITY_ANALYSIS_SPECIFICITY_FLOORS = [0.33, 0.67]

BASE_DIR = Path(".")
COHORT_FILE = BASE_DIR / "BSI_Modelling_Cohorts.xlsx"
SPLIT_FILE = BASE_DIR / "BSI_Locked_Splits.xlsx"
TUNING_FILE = BASE_DIR / "BSI_Hyperparameter_Tuning.xlsx"
OUTPUT_FILE = BASE_DIR / "BSI_Threshold_Selection.xlsx"

SCENARIO_FEATURES = {
    "Scenario A": [
        "Age_years", "Gender_model", "Gram Reaction", "Standard Nomenclature"
    ],
    "Scenario B": [
        "Age_years", "Gender_model", "Gram Reaction"
    ],
}

MODEL_ORDER = ["Logistic Regression", "Random Forest", "XGBoost"]


def require_columns(df, cols, name):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")


def make_preprocessor(features, X):
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in features if c not in numeric]

    transformers = []

    if numeric:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric,
        ))

    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(
                    handle_unknown="ignore", sparse_output=False
                )),
            ]),
            categorical,
        ))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def scale_pos_weight(y):
    y = np.asarray(y).astype(int)
    n_s = int((y == 0).sum())
    n_ns = int((y == 1).sum())
    return max(1.0, n_s / n_ns) if n_ns else 1.0


def build_pipeline(model_name, features, X_fit, params, y_fit):
    pre = make_preprocessor(features, X_fit)

    if model_name == "Logistic Regression":
        model = LogisticRegression(
            C=float(params["C"]),
            solver="lbfgs",
            penalty="l2",
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )

    elif model_name == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=params["max_depth"],
            min_samples_split=2,
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features=params["max_features"],
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    elif model_name == "XGBoost":
        if XGBClassifier is None:
            raise ImportError(
                "XGBoost is required for Phase 14. Install it with: pip install xgboost"
            )
        model = XGBClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            learning_rate=float(params["learning_rate"]),
            min_child_weight=int(params["min_child_weight"]),
            subsample=float(params["subsample"]),
            colsample_bytree=float(params["colsample_bytree"]),
            reg_lambda=1.0,
            reg_alpha=0.0,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            scale_pos_weight=scale_pos_weight(y_fit),
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline([("preprocess", pre), ("model", model)])


def get_cv(y, groups):
    y = np.asarray(y).astype(int)
    minority = min(int((y == 0).sum()), int((y == 1).sum()))
    k = min(N_SPLITS, minority)
    if k < 3:
        return None
    return StratifiedGroupKFold(
        n_splits=k, shuffle=True, random_state=RANDOM_STATE
    )


def probability_scores(model, X):
    return model.predict_proba(X)[:, 1]


def metric_row(y, prob, threshold, framework, scenario, cohort_id, model_name):
    y = np.asarray(y).astype(int)
    pred = (prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    return {
        "Framework": framework,
        "Scenario": scenario,
        "Cohort_ID": cohort_id,
        "Model": model_name,
        "Threshold": float(threshold),
        "N": len(y),
        "N_NS": int((y == 1).sum()),
        "N_S": int((y == 0).sum()),
        "AUROC": roc_auc_score(y, prob) if len(np.unique(y)) == 2 else np.nan,
        "PR_AUC": average_precision_score(y, prob) if len(np.unique(y)) == 2 else np.nan,
        "Sensitivity_NS": tp / (tp + fn) if (tp + fn) else np.nan,
        "Specificity_S": tn / (tn + fp) if (tn + fp) else np.nan,
        "Precision_NS": tp / (tp + fp) if (tp + fp) else np.nan,
        "NPV_S": tn / (tn + fn) if (tn + fn) else np.nan,
        "F1_NS": f1_score(y, pred, zero_division=0),
        "Accuracy": accuracy_score(y, pred),
        "Brier": brier_score_loss(y, prob),
        "False_Susceptible": int(fn),
        "False_Resistant": int(fp),
        "Predicted_NS": int(pred.sum()),
        "Predicted_S": int((pred == 0).sum()),
    }


def select_threshold(y, prob, specificity_floor=PRIMARY_SPECIFICITY_FLOOR):
    """Select a threshold using training/OOF predictions only."""
    y = np.asarray(y).astype(int)
    rows = []
    for t in THRESHOLD_GRID:
        pred = (prob >= t).astype(int)
        if pred.sum() == 0 or pred.sum() == len(pred):
            continue
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) else np.nan
        spec = tn / (tn + fp) if (tn + fp) else np.nan
        f1 = f1_score(y, pred, zero_division=0)
        rows.append({"Threshold":float(t),"Sensitivity_NS":sens,"Specificity_S":spec,"F1_NS":f1,"Youden_J":sens+spec-1,"False_Susceptible":int(fn),"False_Resistant":int(fp),"Predicted_NS":int(pred.sum())})
    if not rows:
        raise ValueError("No non-degenerate threshold available.")
    table=pd.DataFrame(rows)
    eligible=table[table["Specificity_S"]>=specificity_floor].copy()
    if len(eligible):
        eligible=eligible.sort_values(["Sensitivity_NS","Specificity_S","F1_NS"],ascending=[False,False,False])
        best=eligible.iloc[0]
        candidates=eligible[np.isclose(eligible["Sensitivity_NS"],best["Sensitivity_NS"]) & np.isclose(eligible["Specificity_S"],best["Specificity_S"]) & np.isclose(eligible["F1_NS"],best["F1_NS"])].copy()
        candidates["distance_from_0.50"]=abs(candidates["Threshold"]-0.50)
        chosen=candidates.sort_values(["distance_from_0.50","Threshold"]).iloc[0]
        return float(chosen["Threshold"]),table,False,"Specificity_Floor"
    fallback=table.sort_values(["Youden_J","Sensitivity_NS","Specificity_S","F1_NS"],ascending=[False,False,False,False])
    best_j=fallback.iloc[0]["Youden_J"]
    candidates=fallback[np.isclose(fallback["Youden_J"],best_j)].copy()
    candidates["distance_from_0.50"]=abs(candidates["Threshold"]-0.50)
    chosen=candidates.sort_values(["Sensitivity_NS","Specificity_S","F1_NS","distance_from_0.50","Threshold"],ascending=[False,False,False,True,True]).iloc[0]
    return float(chosen["Threshold"]),table,True,"Youden_J_Fallback"


def evaluate_specificity_floor_sensitivity_analysis(
    train, y_train, oof_prob, fold_ids, scenario, cohort_id, model_name
):
    """
    Evaluate pre-specified specificity floors 0.33 and 0.67 using the same
    nested per-fold threshold-selection logic as the primary pooled-OOF rule.

    For each outer OOF validation fold, the threshold is selected from the
    other folds only, then applied to that validation fold. This prevents the
    sensitivity analysis from using the validation fold during threshold
    selection and makes it like-for-like with the primary pooled-OOF analysis.
    """
    metrics = []
    thresholds = []
    candidates = []
    predictions = []

    for floor in SENSITIVITY_ANALYSIS_SPECIFICITY_FLOORS:
        for fold in sorted(np.unique(fold_ids)):
            va = fold_ids == fold
            tr = ~va
            threshold, cand, fallback, rule = select_threshold(
                y_train[tr], oof_prob[tr], specificity_floor=floor
            )

            fold_metric = metric_row(
                y_train[va],
                oof_prob[va],
                threshold,
                f"Pooled_OOF_SA_{floor:.2f}",
                scenario,
                cohort_id,
                model_name,
            )
            fold_metric["OOF_Fold"] = int(fold)
            fold_metric["Specificity_Floor"] = float(floor)
            fold_metric["Specificity_Floor_Fallback"] = bool(fallback)
            metrics.append(fold_metric)

            # Save one prediction-level row per validation-fold isolate so the
            # sensitivity analysis can be recomputed/pooled in Phase 15 without
            # averaging fold-level metrics. Threshold is selected from the
            # complementary folds only.
            for pos in np.where(va)[0]:
                predictions.append({
                    "Framework": f"Pooled_OOF_SA_{floor:.2f}",
                    "Scenario": scenario,
                    "Cohort_ID": cohort_id,
                    "Model": model_name,
                    "Source Row ID": train.iloc[pos]["Source Row ID"],
                    "Split_Group_ID": train.iloc[pos]["Split_Group_ID"],
                    "Observed_NS": int(y_train[pos]),
                    "Predicted_Probability_NS": float(oof_prob[pos]),
                    "Selected_Threshold": float(threshold),
                    "Predicted_NS": int(oof_prob[pos] >= threshold),
                    "OOF_Fold": int(fold),
                    "Specificity_Floor": float(floor),
                })

            thresholds.append({
                "Scenario": scenario,
                "Cohort_ID": cohort_id,
                "Model": model_name,
                "Primary_Framework": "Pooled_OOF",
                "Selected_Threshold": threshold,
                "Threshold_Rule": rule,
                "Specificity_Floor": float(floor),
                "Specificity_Floor_Fallback": bool(fallback),
                "Evaluation_Type": "Pooled_OOF_Sensitivity_Analysis",
                "OOF_Fold": int(fold),
            })

            for _, r in cand.iterrows():
                candidates.append({
                    "Framework": f"Pooled_OOF_SA_{floor:.2f}_Fold_{fold}",
                    "Scenario": scenario,
                    "Cohort_ID": cohort_id,
                    "Model": model_name,
                    **r.to_dict(),
                })

    return metrics, thresholds, candidates, predictions


# ----------------------------
# Load inputs
# ----------------------------
cohorts = pd.read_excel(COHORT_FILE, sheet_name="Scenario_A")
cohorts_b = pd.read_excel(COHORT_FILE, sheet_name="Scenario_B")
splits = pd.read_excel(SPLIT_FILE, sheet_name="Locked_Split_Assignments")
tuning = pd.read_excel(TUNING_FILE, sheet_name="Best_Parameters")

require_columns(
    splits,
    ["Cohort_ID", "Split_Group_ID", "Split", "Outcome_NS"],
    "Locked_Split_Assignments"
)
require_columns(
    tuning,
    ["Scenario", "Cohort_ID", "Model", "Best_Parameters"],
    "Best_Parameters"
)

# Use Scenario A as the master row table; Scenario B contains the same rows.
# Deduplicate by source row identity.
master = cohorts.copy()

if "Source Row ID" in master.columns:
    key = "Source Row ID"
else:
    raise ValueError("Scenario_A must contain Source Row ID.")

# Merge authoritative split assignment.
split_cols = [
    "Source Row ID", "Cohort_ID", "Split_Group_ID", "Split"
]
split_view = splits[split_cols].drop_duplicates()

master = master.drop(columns=["Split_Group_ID"], errors="ignore")
master = master.merge(split_view, on=["Source Row ID", "Cohort_ID"], how="left")

if master["Split"].isna().any():
    raise ValueError("Some modelling rows have no locked split assignment.")

best_lookup = {}
for _, r in tuning.iterrows():
    best_lookup[
        (r["Scenario"], r["Cohort_ID"], r["Model"])
    ] = ast.literal_eval(str(r["Best_Parameters"]))

cohort_ids = sorted(master["Cohort_ID"].dropna().unique())

# Determine primary framework from locked-test minority count.
split_summary = (
    master.groupby(["Cohort_ID", "Split"])["Outcome_NS"]
    .agg(["count", "sum"])
    .reset_index()
)

test_minority = {}
for cid in cohort_ids:
    x = split_summary[
        (split_summary["Cohort_ID"] == cid) &
        (split_summary["Split"].str.upper() == "TEST")
    ]
    if len(x):
        test_n_ns = int(x["sum"].sum())
        test_n_s = int(x["count"].sum() - x["sum"].sum())
        test_minority[cid] = min(test_n_ns, test_n_s)
    else:
        test_minority[cid] = 0

primary_framework = {
    cid: ("Pooled_OOF" if test_minority[cid] < 10 else "Locked_Test")
    for cid in cohort_ids
}

all_thresholds = []
all_metrics = []
predictions = []
qa_rows = []
candidate_tables = []

# ----------------------------
# Phase 14
# ----------------------------
for scenario, features in SCENARIO_FEATURES.items():
    scenario_df = master.copy()

    for cohort_id in cohort_ids:
        df = scenario_df[scenario_df["Cohort_ID"] == cohort_id].copy()
        train = df[df["Split"].str.upper() == "TRAIN"].copy()
        test = df[df["Split"].str.upper() == "TEST"].copy()

        for model_name in MODEL_ORDER:
            params = best_lookup[(scenario, cohort_id, model_name)]

            X_train = train[features].copy()
            y_train = train["Outcome_NS"].astype(int).to_numpy()
            groups = train["Split_Group_ID"].astype(str).to_numpy()

            cv = get_cv(y_train, groups)
            if cv is None:
                qa_rows.append({
                    "Scenario": scenario,
                    "Cohort_ID": cohort_id,
                    "Model": model_name,
                    "Status": "SKIPPED",
                    "Reason": "Training minority <3; CV threshold selection unavailable.",
                })
                continue

            # Outer OOF predictions using Phase 13 tuned parameters.
            oof_prob = np.full(len(train), np.nan, dtype=float)
            fold_ids = np.full(len(train), -1, dtype=int)

            for fold, (tr_idx, va_idx) in enumerate(
                cv.split(X_train, y_train, groups)
            ):
                model = build_pipeline(
                    model_name,
                    features,
                    X_train.iloc[tr_idx],
                    params,
                    y_train[tr_idx],
                )
                model.fit(X_train.iloc[tr_idx], y_train[tr_idx])
                oof_prob[va_idx] = probability_scores(
                    model, X_train.iloc[va_idx]
                )
                fold_ids[va_idx] = fold

            if np.isnan(oof_prob).any():
                raise ValueError(
                    f"Missing OOF predictions: {scenario}, {cohort_id}, {model_name}"
                )

            # For locked-test primary cohorts: select ONE threshold using all
            # training OOF predictions, then fit on all training data.
            if primary_framework[cohort_id] == "Locked_Test":
                threshold, cand, floor_fallback, threshold_rule = select_threshold(y_train, oof_prob)

                for _, r in cand.iterrows():
                    candidate_tables.append({
                        "Framework": "Threshold_CV",
                        "Scenario": scenario,
                        "Cohort_ID": cohort_id,
                        "Model": model_name,
                        **r.to_dict(),
                    })

                # Select the pre-specified specificity-floor sensitivity-analysis
                # thresholds from all training OOF predictions. Evaluation occurs
                # after the locked-test probabilities are generated below.
                locked_sa_records = []
                for sa_floor in SENSITIVITY_ANALYSIS_SPECIFICITY_FLOORS:
                    sa_threshold, sa_cand, sa_fallback, sa_rule = select_threshold(
                        y_train, oof_prob, specificity_floor=sa_floor
                    )
                    locked_sa_records.append((sa_floor, sa_threshold, sa_cand, sa_fallback, sa_rule))

                all_thresholds.append({
                    "Scenario": scenario,
                    "Cohort_ID": cohort_id,
                    "Model": model_name,
                    "Primary_Framework": "Locked_Test",
                    "Selected_Threshold": threshold,
                    "Threshold_Rule": threshold_rule,
                    "Specificity_Floor": PRIMARY_SPECIFICITY_FLOOR,
                    "Specificity_Floor_Fallback": bool(floor_fallback),
                    "Evaluation_Type": "Primary",
                })

                all_metrics.append(
                    metric_row(
                        y_train, oof_prob, threshold, "Training_OOF",
                        scenario, cohort_id, model_name
                    )
                )

                final_model = build_pipeline(
                    model_name, features, X_train, params, y_train
                )
                final_model.fit(X_train, y_train)
                test_prob = probability_scores(final_model, test[features])

                for sa_floor, sa_threshold, sa_cand, sa_fallback, sa_rule in locked_sa_records:
                    all_thresholds.append({
                        "Scenario": scenario,
                        "Cohort_ID": cohort_id,
                        "Model": model_name,
                        "Primary_Framework": "Locked_Test",
                        "Selected_Threshold": sa_threshold,
                        "Threshold_Rule": sa_rule,
                        "Specificity_Floor": float(sa_floor),
                        "Specificity_Floor_Fallback": bool(sa_fallback),
                        "Evaluation_Type": "Locked_Test_Sensitivity_Analysis",
                    })
                    all_metrics.append(
                        metric_row(
                            test["Outcome_NS"].astype(int).to_numpy(),
                            test_prob,
                            sa_threshold,
                            f"Locked_Test_SA_{sa_floor:.2f}",
                            scenario,
                            cohort_id,
                            model_name,
                        )
                    )
                    # Save isolate-level locked-test sensitivity-analysis
                    # predictions for Phase 15. These probabilities come from
                    # the final model fit on training data only; the SA
                    # threshold was selected from training OOF predictions.
                    for i, (_, rr) in enumerate(test.iterrows()):
                        predictions.append({
                            "Framework": f"Locked_Test_SA_{sa_floor:.2f}",
                            "Scenario": scenario,
                            "Cohort_ID": cohort_id,
                            "Model": model_name,
                            "Source Row ID": rr["Source Row ID"],
                            "Split_Group_ID": rr["Split_Group_ID"],
                            "Observed_NS": int(rr["Outcome_NS"]),
                            "Predicted_Probability_NS": float(test_prob[i]),
                            "Selected_Threshold": float(sa_threshold),
                            "Predicted_NS": int(test_prob[i] >= sa_threshold),
                            "Specificity_Floor": float(sa_floor),
                        })
                    for _, r in sa_cand.iterrows():
                        candidate_tables.append({
                            "Framework": f"Threshold_CV_SA_{sa_floor:.2f}",
                            "Scenario": scenario,
                            "Cohort_ID": cohort_id,
                            "Model": model_name,
                            **r.to_dict(),
                        })

                test_metrics = metric_row(
                    test["Outcome_NS"].astype(int).to_numpy(),
                    test_prob,
                    threshold,
                    "Locked_Test",
                    scenario,
                    cohort_id,
                    model_name,
                )
                all_metrics.append(test_metrics)

                for i, (_, rr) in enumerate(test.iterrows()):
                    predictions.append({
                        "Framework": "Locked_Test",
                        "Scenario": scenario,
                        "Cohort_ID": cohort_id,
                        "Model": model_name,
                        "Source Row ID": rr["Source Row ID"],
                        "Split_Group_ID": rr["Split_Group_ID"],
                        "Observed_NS": int(rr["Outcome_NS"]),
                        "Predicted_Probability_NS": float(test_prob[i]),
                        "Selected_Threshold": threshold,
                        "Predicted_NS": int(test_prob[i] >= threshold),
                    })

            else:
                # Small-test fallback: nested threshold selection across the
                # outer OOF folds. Threshold for each validation fold is chosen
                # only from the other OOF folds.
                nested_rows = []

                for fold in sorted(np.unique(fold_ids)):
                    va = fold_ids == fold
                    tr = ~va

                    fold_threshold, cand, fold_floor_fallback, fold_threshold_rule = select_threshold(
                        y_train[tr], oof_prob[tr]
                    )

                    for _, r in cand.iterrows():
                        candidate_tables.append({
                            "Framework": f"Nested_Threshold_Fold_{fold}",
                            "Scenario": scenario,
                            "Cohort_ID": cohort_id,
                            "Model": model_name,
                            **r.to_dict(),
                        })

                    nested_rows.append({
                        "fold": fold,
                        "threshold": fold_threshold
                    })

                    all_thresholds.append({
                        "Scenario": scenario,
                        "Cohort_ID": cohort_id,
                        "Model": model_name,
                        "Primary_Framework": "Pooled_OOF",
                        "Selected_Threshold": fold_threshold,
                        "Threshold_Rule": fold_threshold_rule,
                        "Specificity_Floor": PRIMARY_SPECIFICITY_FLOOR,
                        "Specificity_Floor_Fallback": bool(fold_floor_fallback),
                        "Evaluation_Type": "Nested_Primary",
                    })

                    fold_metrics = metric_row(
                        y_train[va],
                        oof_prob[va],
                        fold_threshold,
                        "Pooled_OOF",
                        scenario,
                        cohort_id,
                        model_name,
                    )
                    fold_metrics["OOF_Fold"] = int(fold)
                    all_metrics.append(fold_metrics)

                    for pos in np.where(va)[0]:
                        predictions.append({
                            "Framework": "Pooled_OOF",
                            "Scenario": scenario,
                            "Cohort_ID": cohort_id,
                            "Model": model_name,
                            "Source Row ID": train.iloc[pos]["Source Row ID"],
                            "Split_Group_ID": train.iloc[pos]["Split_Group_ID"],
                            "Observed_NS": int(y_train[pos]),
                            "Predicted_Probability_NS": float(oof_prob[pos]),
                            "Selected_Threshold": fold_threshold,
                            "Predicted_NS": int(oof_prob[pos] >= fold_threshold),
                            "OOF_Fold": int(fold),
                        })

                # Pre-specified sensitivity analyses use the SAME nested
                # per-fold threshold-selection logic as the primary pooled-OOF rule.
                sa_metrics, sa_thresholds, sa_candidates, sa_predictions = evaluate_specificity_floor_sensitivity_analysis(
                    train, y_train, oof_prob, fold_ids, scenario, cohort_id, model_name
                )
                all_metrics.extend(sa_metrics)
                all_thresholds.extend(sa_thresholds)
                candidate_tables.extend(sa_candidates)
                predictions.extend(sa_predictions)

                # Secondary locked-test result using a threshold selected from
                # all training OOF predictions, retained for descriptive use.
                threshold_secondary, _, secondary_floor_fallback, secondary_threshold_rule = select_threshold(y_train, oof_prob)
                final_model = build_pipeline(
                    model_name, features, X_train, params, y_train
                )
                final_model.fit(X_train, y_train)
                test_prob = probability_scores(final_model, test[features])

                secondary = metric_row(
                    test["Outcome_NS"].astype(int).to_numpy(),
                    test_prob,
                    threshold_secondary,
                    "Locked_Test_Secondary",
                    scenario,
                    cohort_id,
                    model_name,
                )
                all_metrics.append(secondary)

                all_thresholds.append({"Scenario":scenario,"Cohort_ID":cohort_id,"Model":model_name,"Primary_Framework":"Pooled_OOF","Selected_Threshold":threshold_secondary,"Threshold_Rule":secondary_threshold_rule,"Specificity_Floor":PRIMARY_SPECIFICITY_FLOOR,"Specificity_Floor_Fallback":bool(secondary_floor_fallback),"Evaluation_Type":"Locked_Test_Secondary"})

                for i, (_, rr) in enumerate(test.iterrows()):
                    predictions.append({
                        "Framework": "Locked_Test_Secondary",
                        "Scenario": scenario,
                        "Cohort_ID": cohort_id,
                        "Model": model_name,
                        "Source Row ID": rr["Source Row ID"],
                        "Split_Group_ID": rr["Split_Group_ID"],
                        "Observed_NS": int(rr["Outcome_NS"]),
                        "Predicted_Probability_NS": float(test_prob[i]),
                        "Selected_Threshold": threshold_secondary,
                        "Predicted_NS": int(test_prob[i] >= threshold_secondary),
                    })

            qa_rows.append({
                "Scenario": scenario,
                "Cohort_ID": cohort_id,
                "Model": model_name,
                "Status": "PASS",
                "Primary_Framework": primary_framework[cohort_id],
                "Training_N": len(train),
                "Training_Minority": int(
                    min((y_train == 0).sum(), (y_train == 1).sum())
                ),
                "Test_N": len(test),
                "Test_Minority": test_minority[cohort_id],
                "CV_Folds": int(len(np.unique(fold_ids))),
                "Locked_Test_Used_For_Threshold": "NO",
            })

# ----------------------------
# QA
# ----------------------------
qa_df = pd.DataFrame(qa_rows)
threshold_df = pd.DataFrame(all_thresholds)
metrics_df = pd.DataFrame(all_metrics)
pred_df = pd.DataFrame(predictions)
candidate_df = pd.DataFrame(candidate_tables)

expected = len(cohort_ids) * len(SCENARIO_FEATURES) * len(MODEL_ORDER)
actual = len(
    qa_df[["Scenario", "Cohort_ID", "Model"]].drop_duplicates()
)

qa_summary = [
    ("Eligible cohorts", len(cohort_ids)),
    ("Scenarios", len(SCENARIO_FEATURES)),
    ("Models", len(MODEL_ORDER)),
    ("Expected Scenario × Cohort × Model runs", expected),
    ("Actual Scenario × Cohort × Model runs", actual),
    ("Run completeness", "PASS" if expected == actual else "FAIL"),
    ("CV method", "StratifiedGroupKFold"),
    ("Group variable", "Split_Group_ID"),
    ("Threshold candidates", "0.01 to 0.99"),
    ("Primary specificity floor", PRIMARY_SPECIFICITY_FLOOR),
    ("Sensitivity-analysis specificity floors", "0.33 and 0.67"),
    ("Sensitivity-analysis evaluation", "Calculated on evaluation data; pooled-OOF uses same nested per-fold threshold rule"),
    ("Threshold primary objective", "Maximize Sensitivity_NS subject to specificity floor"),
    ("Threshold tie-breaker 1", "Maximize Specificity_S"),
    ("Threshold tie-breaker 2", "Maximize F1_NS"),
    ("Degenerate all-S/all-NS thresholds", "Excluded"),
    ("Specificity-floor fallback", "Youden J if no candidate reaches floor"),
    ("Fallback flagged", "YES"),
    ("Locked test used for threshold selection", "NO"),
    ("Sensitivity-analysis metric rows", int(metrics_df["Framework"].astype(str).str.contains("_SA_").sum()) if not metrics_df.empty else 0),
    ("Sensitivity-analysis prediction rows", int(pred_df["Framework"].astype(str).str.contains("_SA_").sum()) if not pred_df.empty else 0),
    ("Sensitivity-analysis prediction frameworks", "Pooled_OOF_SA_0.33 / Pooled_OOF_SA_0.67 and Locked_Test_SA_0.33 / Locked_Test_SA_0.67"),
    ("Phase 13 tuned parameters", "Used"),
    ("Final autonomous prescribing", "Not applicable"),
]

with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
    pd.DataFrame(qa_summary, columns=["Check", "Value"]).to_excel(
        writer, sheet_name="Threshold_QA", index=False
    )
    threshold_df.to_excel(
        writer, sheet_name="Selected_Thresholds", index=False
    )
    metrics_df.to_excel(
        writer, sheet_name="Threshold_Metrics", index=False
    )
    pred_df.to_excel(
        writer, sheet_name="Threshold_Predictions", index=False
    )
    candidate_df.to_excel(
        writer, sheet_name="Threshold_Candidates", index=False
    )
    qa_df.to_excel(
        writer, sheet_name="Run_Detail_QA", index=False
    )

print("Phase 14 complete:", OUTPUT_FILE.resolve())
print("Expected runs:", expected)
print("Actual runs:", actual)
print("Primary frameworks:")
print(pd.Series(primary_framework).value_counts().to_dict())
print("Threshold selection: training/CV only")
print("Locked test used for threshold selection: NO")
