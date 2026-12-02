"""
BSI ML PROJECT — PHASE 12A
Logistic Regression core model.

Inputs
------
1. BSI_Modelling_Cohorts.xlsx
2. BSI_Locked_Splits.xlsx
3. BSI_Preprocessing_Imbalance.xlsx
4. BSI_Baselines.xlsx

Output
------
BSI_Logistic_Regression.xlsx

Frozen-methodology rules carried forward
-----------------------------------------
- One binary model per eligible antibiotic x Gram cohort.
- Outcome: NS (I+R) = 1; S = 0.
- Scenario A: Age + Gender + Gram Reaction + Standard Nomenclature.
- Scenario B: Age + Gender + Gram Reaction; organism identity withheld.
- Gram-negative and Gram-positive cohorts modelled separately.
- Locked train/test assignments are consumed exactly as provided; no split is regenerated.
- Repeat-isolate/exact-duplicate Split_Group_IDs are kept together during CV.
- Preprocessing is fitted inside each training fold/model pipeline.
- Age: median imputation + StandardScaler.
- Gender/Gram/organism: most-frequent imputation where applicable + OneHotEncoder.
- class_weight='balanced' is the default imbalance strategy.
- Logistic Regression is a fixed core model here; hyperparameter tuning belongs to Phase 13.
- Threshold selection belongs to Phase 14. Phase 12 reports probabilities and provisional
  classification metrics at threshold 0.50 only; this threshold is NOT the final clinical threshold.
- If locked-test minority <10, pooled OOF CV is the primary evaluation framework. The locked
  test evaluation remains supplementary.
- Otherwise, the locked test set is the primary evaluation framework.
- No test observations are used for preprocessing, CV, model fitting, or threshold selection.
- No SMOTE is used in this core model phase.
- Logistic coefficients are extracted from a final model fitted on the full training set and
  are descriptive; primary performance for small-test cohorts remains pooled OOF performance.

Important implementation note
-----------------------------
Gram Reaction is constant within an antibiotic x Gram-specific cohort. It is retained in the
feature schema because the frozen methodology explicitly declares it as a predictor, but it is
not expected to carry within-cohort discriminatory information.
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
COHORT_FILE = Path("BSI_Modelling_Cohorts.xlsx")
SPLIT_FILE = Path("BSI_Locked_Splits.xlsx")
PREPROCESSING_FILE = Path("BSI_Preprocessing_Imbalance.xlsx")
BASELINE_FILE = Path("BSI_Baselines.xlsx")
OUTPUT_FILE = Path("BSI_Logistic_Regression.xlsx")

RANDOM_STATE = 42
N_SPLITS_DEFAULT = 5
PROVISIONAL_THRESHOLD = 0.50
MIN_TEST_MINORITY_FOR_PRIMARY = 10

SCENARIO_FEATURES = {
    "Scenario_A": ["Age_years", "Gender_model", "Gram Reaction", "Standard Nomenclature"],
    "Scenario_B": ["Age_years", "Gender_model", "Gram Reaction"],
}
NUMERIC_FEATURES = ["Age_years"]
CATEGORICAL_FEATURES = ["Gender_model", "Gram Reaction", "Standard Nomenclature"]

# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------
def make_ohe():
    """Support both newer and older scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def normalise_split(x):
    return str(x).strip().upper()


def safe_div(a, b):
    return float(a / b) if b else np.nan


def classification_metrics(y_true, probability, threshold=PROVISIONAL_THRESHOLD):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    pred = (p >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    result = {
        "N": len(y),
        "S_actual": int((y == 0).sum()),
        "NS_actual": int((y == 1).sum()),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "Accuracy": accuracy_score(y, pred),
        "Sensitivity": safe_div(tp, tp + fn),
        "Specificity": safe_div(tn, tn + fp),
        "Precision": precision_score(y, pred, zero_division=0),
        "NPV": safe_div(tn, tn + fn),
        "F1": f1_score(y, pred, zero_division=0),
        # NS is the positive class. False-susceptible = actual NS predicted S (FN).
        # False-resistant = actual S predicted NS (FP).
        "False_Susceptible_Rate": safe_div(fn, tp + fn),
        "False_Resistant_Rate": safe_div(fp, tn + fp),
        "AUROC": np.nan,
        "PR_AUC": np.nan,
        "Brier_Score": np.nan,
    }

    if len(np.unique(y)) == 2:
        result["AUROC"] = roc_auc_score(y, p)
        result["PR_AUC"] = average_precision_score(y, p)
    result["Brier_Score"] = brier_score_loss(y, p)
    return result


def load_inputs():
    cohort = pd.read_excel(COHORT_FILE, sheet_name="Cohort_Long")
    splits = pd.read_excel(SPLIT_FILE, sheet_name="Locked_Split_Assignments")
    split_summary = pd.read_excel(SPLIT_FILE, sheet_name="Split_Summary")
    prep_qa = pd.read_excel(PREPROCESSING_FILE, sheet_name="Preprocessing_QA")
    prep_imbalance = pd.read_excel(PREPROCESSING_FILE, sheet_name="Imbalance_Summary")
    baseline_metrics = pd.read_excel(BASELINE_FILE, sheet_name="Baseline_Metrics")
    baseline_frameworks = pd.read_excel(BASELINE_FILE, sheet_name="Cohort_Frameworks")

    required_cohort = {
        "Source Row ID", "Antibiotic", "Gram group", "Outcome_NS", "Age_years",
        "Gender_model", "Gram Reaction", "Standard Nomenclature", "Cohort_ID", "Split_Group_ID",
    }
    required_split = {"Source Row ID", "Cohort_ID", "Split", "Split_Group_ID"}
    missing = required_cohort - set(cohort.columns)
    if missing:
        raise KeyError(f"Missing Cohort_Long columns: {sorted(missing)}")
    missing = required_split - set(splits.columns)
    if missing:
        raise KeyError(f"Missing Locked_Split_Assignments columns: {sorted(missing)}")

    cohort["Source Row ID"] = pd.to_numeric(cohort["Source Row ID"], errors="raise").astype(int)
    splits["Source Row ID"] = pd.to_numeric(splits["Source Row ID"], errors="raise").astype(int)
    cohort["Outcome_NS"] = pd.to_numeric(cohort["Outcome_NS"], errors="raise").astype(int)
    splits["Split"] = splits["Split"].map(normalise_split)

    if not set(splits["Split"].dropna().unique()) <= {"TRAIN", "TEST"}:
        raise ValueError("Unexpected split labels in locked split file.")

    # The split file is authoritative for assignment. Merge only the split label.
    split_map = splits[["Source Row ID", "Cohort_ID", "Split"]].copy()
    cohort = cohort.merge(
        split_map,
        on=["Source Row ID", "Cohort_ID"],
        how="left",
        validate="one_to_one",
    )
    if cohort["Split"].isna().any():
        raise ValueError("Some modelling records have no locked split assignment.")

    # Validate group indivisibility before any model fitting.
    group_split_counts = cohort.groupby(["Cohort_ID", "Split_Group_ID"])["Split"].nunique()
    if (group_split_counts > 1).any():
        raise ValueError("At least one Split_Group_ID appears in both TRAIN and TEST.")

    return cohort, splits, split_summary, prep_qa, prep_imbalance, baseline_metrics, baseline_frameworks


def validate_phase10(prep_qa, prep_imbalance):
    checks = dict(zip(prep_qa["Check"].astype(str), prep_qa["Result"].astype(str)))
    expected = {
        "Train/test split already locked": "YES",
        "Preprocessing fitted from training folds only": "YES",
        "One-hot encoding for categorical variables": "YES",
        "Scaling for Logistic Regression": "YES",
        "Default imbalance strategy": "class_weight='balanced'",
        "Test set used for preprocessing fitting": "NO",
    }
    failures = []
    for key, value in expected.items():
        if checks.get(key) != value:
            failures.append(f"Phase 10 QA mismatch: {key!r} expected {value!r}, found {checks.get(key)!r}")
    if failures:
        raise ValueError("\n".join(failures))

    if len(prep_imbalance) != 25:
        raise ValueError(f"Expected 25 eligible cohorts in Phase 10, found {len(prep_imbalance)}.")


def build_pipeline(features):
    numeric = [f for f in features if f in NUMERIC_FEATURES]
    categorical = [f for f in features if f in CATEGORICAL_FEATURES]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_ohe()),
    ])

    transformers = []
    if numeric:
        transformers.append(("numeric", numeric_pipe, numeric))
    if categorical:
        transformers.append(("categorical", categorical_pipe, categorical))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    model = LogisticRegression(
        penalty="l2",
        solver="liblinear",
        class_weight="balanced",
        max_iter=2000,
        random_state=RANDOM_STATE,
    )
    return Pipeline([
        ("preprocess", preprocessor),
        ("model", model),
    ])


def choose_cv_folds(train):
    minority = int(train["Outcome_NS"].value_counts().min())
    n_groups = train["Split_Group_ID"].nunique()
    k = min(N_SPLITS_DEFAULT, minority, n_groups)
    if minority < 3:
        return None, minority, n_groups
    return int(k), minority, n_groups


def pooled_oof_predictions(train, features, cohort_id, scenario):
    k, minority, n_groups = choose_cv_folds(train)
    if k is None:
        raise ValueError(f"{cohort_id}/{scenario}: training minority <3; CV is not permitted.")

    X = train[features].copy()
    y = train["Outcome_NS"].astype(int).to_numpy()
    groups = train["Split_Group_ID"].astype(str).to_numpy()

    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    fold_rows = []
    seen = np.zeros(len(train), dtype=int)

    for fold, (tr_idx, va_idx) in enumerate(splitter.split(X, y, groups), start=1):
        fold_model = build_pipeline(features)
        fold_model.fit(X.iloc[tr_idx], y[tr_idx])
        p = fold_model.predict_proba(X.iloc[va_idx])[:, 1]
        seen[va_idx] += 1
        for idx, prob in zip(va_idx, p):
            rows.append({
                "Cohort_ID": cohort_id,
                "Scenario": scenario,
                "Source Row ID": int(train.iloc[idx]["Source Row ID"]),
                "Split": "TRAIN",
                "Evaluation_Framework": "POOLED_OOF",
                "Fold": fold,
                "Outcome_NS": int(y[idx]),
                "Predicted_Probability_NS": float(prob),
                "Predicted_NS_0.50": int(prob >= PROVISIONAL_THRESHOLD),
            })
        fold_rows.append({
            "Cohort_ID": cohort_id,
            "Scenario": scenario,
            "Fold": fold,
            "N_train_fold": len(tr_idx),
            "N_validation_fold": len(va_idx),
            "S_train_fold": int((y[tr_idx] == 0).sum()),
            "NS_train_fold": int((y[tr_idx] == 1).sum()),
            "S_validation_fold": int((y[va_idx] == 0).sum()),
            "NS_validation_fold": int((y[va_idx] == 1).sum()),
        })

    if not np.all(seen == 1):
        raise ValueError(f"OOF coverage failure for {cohort_id}/{scenario}.")
    return pd.DataFrame(rows), pd.DataFrame(fold_rows), k


def locked_test_predictions(train, test, features, cohort_id, scenario):
    model = build_pipeline(features)
    model.fit(train[features], train["Outcome_NS"].astype(int))
    p = model.predict_proba(test[features])[:, 1]
    pred = pd.DataFrame({
        "Cohort_ID": cohort_id,
        "Scenario": scenario,
        "Source Row ID": test["Source Row ID"].astype(int).to_numpy(),
        "Split": "TEST",
        "Evaluation_Framework": "LOCKED_TEST",
        "Fold": np.nan,
        "Outcome_NS": test["Outcome_NS"].astype(int).to_numpy(),
        "Predicted_Probability_NS": p,
        "Predicted_NS_0.50": (p >= PROVISIONAL_THRESHOLD).astype(int),
    })
    return pred, model


def extract_coefficients(model, features, cohort_id, scenario):
    pre = model.named_steps["preprocess"]
    lr = model.named_steps["model"]
    names = pre.get_feature_names_out()
    coef = lr.coef_[0]
    rows = []
    for name, value in zip(names, coef):
        rows.append({
            "Cohort_ID": cohort_id,
            "Scenario": scenario,
            "Feature": str(name),
            "Coefficient": float(value),
            "Odds_Ratio": float(np.exp(value)),
            "Interpretation": "Positive coefficient increases predicted NS odds; negative coefficient decreases predicted NS odds; association only.",
            "Model_Fit": "Full training set",
        })
    return pd.DataFrame(rows)


def framework_row(c, scenario, primary_framework, k):
    return {
        "Cohort_ID": c["Cohort_ID"].iloc[0],
        "Antibiotic": c["Antibiotic"].iloc[0],
        "Gram group": c["Gram group"].iloc[0],
        "Scenario": scenario,
        "N_total": len(c),
        "N_train": int((c["Split"] == "TRAIN").sum()),
        "N_test": int((c["Split"] == "TEST").sum()),
        "Train_S": int(((c["Split"] == "TRAIN") & (c["Outcome_NS"] == 0)).sum()),
        "Train_NS": int(((c["Split"] == "TRAIN") & (c["Outcome_NS"] == 1)).sum()),
        "Test_S": int(((c["Split"] == "TEST") & (c["Outcome_NS"] == 0)).sum()),
        "Test_NS": int(((c["Split"] == "TEST") & (c["Outcome_NS"] == 1)).sum()),
        "Train_Minority": int(c.loc[c["Split"] == "TRAIN", "Outcome_NS"].value_counts().min()),
        "Test_Minority": int(c.loc[c["Split"] == "TEST", "Outcome_NS"].value_counts().min()),
        "Primary_Framework": primary_framework,
        "CV_Folds": k,
    }


def main():
    required_files = [COHORT_FILE, SPLIT_FILE, PREPROCESSING_FILE, BASELINE_FILE]
    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(f"Missing required input: {path.resolve()}")

    cohort, splits, split_summary, prep_qa, prep_imbalance, baseline_metrics, baseline_frameworks = load_inputs()
    validate_phase10(prep_qa, prep_imbalance)

    # Confirm the authoritative modelling cohorts are exactly 25.
    cohort_ids = sorted(cohort["Cohort_ID"].unique())
    if len(cohort_ids) != 25:
        raise ValueError(f"Expected 25 eligible cohorts, found {len(cohort_ids)}.")

    all_metrics = []
    all_predictions = []
    all_coefficients = []
    all_folds = []
    frameworks = []
    qa_rows = []
    model_defs = []
    failures = []

    for cohort_id in cohort_ids:
        c = cohort.loc[cohort["Cohort_ID"].eq(cohort_id)].copy()
        c = c.sort_values("Source Row ID").reset_index(drop=True)
        train = c.loc[c["Split"].eq("TRAIN")].copy()
        test = c.loc[c["Split"].eq("TEST")].copy()
        test_minority = int(test["Outcome_NS"].value_counts().min())
        primary_framework = "POOLED_OOF" if test_minority < MIN_TEST_MINORITY_FOR_PRIMARY else "LOCKED_TEST"

        for scenario, features in SCENARIO_FEATURES.items():
            try:
                k, train_minority, n_groups = choose_cv_folds(train)
                if k is None:
                    raise ValueError("Training minority <3; frozen CV rule excludes this cohort.")

                # Pooled OOF is always generated from training data. It is primary for small-test cohorts.
                oof_pred, fold_df, actual_k = pooled_oof_predictions(train, features, cohort_id, scenario)
                all_predictions.append(oof_pred)
                all_folds.append(fold_df)

                oof_metric = classification_metrics(
                    oof_pred["Outcome_NS"].to_numpy(),
                    oof_pred["Predicted_Probability_NS"].to_numpy(),
                )
                oof_metric.update({
                    "Cohort_ID": cohort_id,
                    "Antibiotic": c["Antibiotic"].iloc[0],
                    "Gram group": c["Gram group"].iloc[0],
                    "Scenario": scenario,
                    "Method": "Logistic Regression",
                    "Evaluation_Framework": "POOLED_OOF",
                    "Primary": primary_framework == "POOLED_OOF",
                    "Test_Minority": test_minority,
                    "Training_Minority": train_minority,
                    "OOF_Folds": actual_k,
                    "Threshold": PROVISIONAL_THRESHOLD,
                    "Threshold_Status": "PROVISIONAL — Phase 14 threshold selection pending",
                })
                all_metrics.append(oof_metric)

                # Locked test is evaluated once per cohort/scenario and remains supplementary when small.
                test_pred, final_model = locked_test_predictions(train, test, features, cohort_id, scenario)
                all_predictions.append(test_pred)
                test_metric = classification_metrics(
                    test_pred["Outcome_NS"].to_numpy(),
                    test_pred["Predicted_Probability_NS"].to_numpy(),
                )
                test_metric.update({
                    "Cohort_ID": cohort_id,
                    "Antibiotic": c["Antibiotic"].iloc[0],
                    "Gram group": c["Gram group"].iloc[0],
                    "Scenario": scenario,
                    "Method": "Logistic Regression",
                    "Evaluation_Framework": "LOCKED_TEST",
                    "Primary": primary_framework == "LOCKED_TEST",
                    "Test_Minority": test_minority,
                    "Training_Minority": train_minority,
                    "OOF_Folds": actual_k,
                    "Threshold": PROVISIONAL_THRESHOLD,
                    "Threshold_Status": "PROVISIONAL — Phase 14 threshold selection pending",
                })
                all_metrics.append(test_metric)

                all_coefficients.append(extract_coefficients(final_model, features, cohort_id, scenario))
                frameworks.append(framework_row(c, scenario, primary_framework, actual_k))

                qa_rows.append({
                    "Cohort_ID": cohort_id,
                    "Scenario": scenario,
                    "Status": "PASS",
                    "Primary_Framework": primary_framework,
                    "Training_Minority": train_minority,
                    "Test_Minority": test_minority,
                    "CV_Folds": actual_k,
                    "Group_Constraint_Checked": "YES",
                    "Test_Used_In_CV": "NO",
                    "Test_Used_In_Preprocessing": "NO",
                    "Class_Weight": "balanced",
                    "SMOTE": "NO",
                })
            except Exception as exc:
                failures.append(f"{cohort_id}/{scenario}: {exc}")
                qa_rows.append({
                    "Cohort_ID": cohort_id,
                    "Scenario": scenario,
                    "Status": "FAIL",
                    "Error": str(exc),
                })

    if failures:
        raise RuntimeError("Phase 12 Logistic Regression failed:\n" + "\n".join(failures))

    metrics_df = pd.DataFrame(all_metrics)
    predictions_df = pd.concat(all_predictions, ignore_index=True)
    coefficients_df = pd.concat(all_coefficients, ignore_index=True)
    folds_df = pd.concat(all_folds, ignore_index=True)
    frameworks_df = pd.DataFrame(frameworks)
    qa_df = pd.DataFrame(qa_rows)

    # Direct comparison with Phase 11 using the same primary evaluation framework.
    primary_lr = metrics_df.loc[metrics_df["Primary"]].copy()
    primary_base = baseline_metrics.loc[baseline_metrics["Primary"].astype(bool)].copy()
    primary_base = primary_base.rename(columns={"Method": "Baseline_Method"})

    comparison_rows = []
    for _, r in primary_lr.iterrows():
        b = primary_base.loc[
            primary_base["Cohort_ID"].eq(r["Cohort_ID"]) &
            primary_base["Evaluation_Framework"].eq("Locked test set" if r["Evaluation_Framework"] == "LOCKED_TEST" else "Pooled OOF CV")
        ]
        for _, br in b.iterrows():
            comparison_rows.append({
                "Cohort_ID": r["Cohort_ID"],
                "Antibiotic": r["Antibiotic"],
                "Gram group": r["Gram group"],
                "Scenario": r["Scenario"],
                "Evaluation_Framework": r["Evaluation_Framework"],
                "Logistic_AUROC": r["AUROC"],
                "Logistic_PR_AUC": r["PR_AUC"],
                "Logistic_F1": r["F1"],
                "Logistic_Sensitivity": r["Sensitivity"],
                "Logistic_Specificity": r["Specificity"],
                "Logistic_Precision": r["Precision"],
                "Logistic_NPV": r["NPV"],
                "Logistic_Accuracy": r["Accuracy"],
                "Logistic_Brier": r["Brier_Score"],
                "Baseline_Method": br["Baseline_Method"],
                "Baseline_AUROC": br["AUROC"],
                "Baseline_PR_AUC": br["PR_AUC"],
                "Baseline_F1": br["F1"],
                "Baseline_Sensitivity": br["Sensitivity"],
                "Baseline_Specificity": br["Specificity"],
                "Baseline_Precision": br["Precision"],
                "Baseline_NPV": br["NPV"],
                "Baseline_Accuracy": br["Accuracy"],
                "Baseline_Brier": br["Brier_Score"],
            })
    comparison_df = pd.DataFrame(comparison_rows)

    model_defs_df = pd.DataFrame([
        {"Item":"Model", "Value":"Logistic Regression"},
        {"Item":"Outcome", "Value":"NS (I+R) = 1; S = 0"},
        {"Item":"Scenario A", "Value":"Age_years + Gender_model + Gram Reaction + Standard Nomenclature"},
        {"Item":"Scenario B", "Value":"Age_years + Gender_model + Gram Reaction"},
        {"Item":"Numeric preprocessing", "Value":"Median imputation + StandardScaler"},
        {"Item":"Categorical preprocessing", "Value":"Most-frequent imputation + OneHotEncoder(handle_unknown='ignore')"},
        {"Item":"Class imbalance", "Value":"class_weight='balanced'"},
        {"Item":"Solver", "Value":"liblinear; L2 penalty; max_iter=2000"},
        {"Item":"Hyperparameter tuning", "Value":"Not performed — Phase 13"},
        {"Item":"Threshold", "Value":"0.50 provisional only — final threshold selection is Phase 14"},
        {"Item":"Primary small-test framework", "Value":"Pooled OOF when test minority <10"},
        {"Item":"Primary large-test framework", "Value":"Locked test when test minority >=10"},
        {"Item":"SMOTE", "Value":"Not used in core model phase"},
        {"Item":"Interpretation", "Value":"Coefficient direction/effect size; association, not causality"},
    ])

    qa_summary = pd.DataFrame([
        {"Check":"Eligible cohorts processed", "Result":len(cohort_ids)},
        {"Check":"Scenarios per cohort", "Result":2},
        {"Check":"Expected model runs", "Result":len(cohort_ids)*2},
        {"Check":"Successful model runs", "Result":len(qa_df.loc[qa_df["Status"].eq("PASS")])},
        {"Check":"Locked split regenerated", "Result":"NO"},
        {"Check":"Repeat/exact duplicate group constraint rechecked", "Result":"YES"},
        {"Check":"Test data used in preprocessing", "Result":"NO"},
        {"Check":"Test data used in CV", "Result":"NO"},
        {"Check":"Class weighting", "Result":"class_weight='balanced'"},
        {"Check":"SMOTE used", "Result":"NO"},
        {"Check":"Hyperparameter tuning", "Result":"NO — Phase 13"},
        {"Check":"Final threshold selection", "Result":"NO — Phase 14"},
        {"Check":"Primary pooled-OOF cohorts", "Result":int(frameworks_df["Primary_Framework"].eq("POOLED_OOF").sum()/2)},
        {"Check":"Primary locked-test cohorts", "Result":int(frameworks_df["Primary_Framework"].eq("LOCKED_TEST").sum()/2)},
    ])

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        qa_summary.to_excel(writer, sheet_name="Logistic_QA", index=False)
        frameworks_df.to_excel(writer, sheet_name="Cohort_Frameworks", index=False)
        metrics_df.to_excel(writer, sheet_name="Logistic_Metrics", index=False)
        predictions_df.to_excel(writer, sheet_name="Logistic_Predictions", index=False)
        coefficients_df.to_excel(writer, sheet_name="Logistic_Coefficients", index=False)
        folds_df.to_excel(writer, sheet_name="OOF_Fold_Assignments", index=False)
        comparison_df.to_excel(writer, sheet_name="Model_vs_Baselines", index=False)
        model_defs_df.to_excel(writer, sheet_name="Model_Definitions", index=False)
        qa_df.to_excel(writer, sheet_name="Run_Detail_QA", index=False)

    print(f"Phase 12A complete: {OUTPUT_FILE.resolve()}")
    print(f"Eligible cohorts: {len(cohort_ids)}")
    print(f"Scenario-model runs: {len(cohort_ids)*2}")
    print(f"Primary locked-test cohorts: {sum(frameworks_df['Primary_Framework'].eq('LOCKED_TEST'))//2}")
    print(f"Primary pooled-OOF cohorts: {sum(frameworks_df['Primary_Framework'].eq('POOLED_OOF'))//2}")
    print("Logistic Regression trained with class_weight='balanced'.")
    print("Threshold 0.50 is provisional only; final threshold selection is deferred to Phase 14.")
    print("Locked train/test split was not modified or regenerated.")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
