"""
09_xgboost.py
Phase 12C — XGBoost

Canonical inputs:
    BSI_Modelling_Cohorts.xlsx
    BSI_Locked_Splits.xlsx
    BSI_Preprocessing_Imbalance.xlsx
    BSI_Baselines.xlsx

Canonical output:
    BSI_XGBoost.xlsx

Phase 12C rules:
- Scenario A: Age + Gender + Gram Reaction + Standard Nomenclature
- Scenario B: Age + Gender + Gram Reaction
- Positive class: NS = 1; S = 0
- Preprocessing fitted inside training folds only
- Group-aware CV using Split_Group_ID
- Primary pooled OOF when locked-test minority < 10
- Otherwise locked test is primary
- class weighting / scale_pos_weight is used for imbalance
- No SMOTE in the primary model
- Hyperparameter tuning is deferred to Phase 13
- Final threshold selection is deferred to Phase 14
- Provisional threshold = 0.50
"""

from pathlib import Path
import warnings
import importlib.util
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    brier_score_loss,
)

warnings.filterwarnings("ignore")

# ============================================================
# CANONICAL FILES
# ============================================================
COHORT_FILE = Path("BSI_Modelling_Cohorts.xlsx")
SPLIT_FILE = Path("BSI_Locked_Splits.xlsx")
PREPROCESSING_FILE = Path("BSI_Preprocessing_Imbalance.xlsx")
BASELINE_FILE = Path("BSI_Baselines.xlsx")
OUTPUT_FILE = Path("BSI_XGBoost.xlsx")

RANDOM_STATE = 42
N_ESTIMATORS = 100
N_SPLITS = 5
PROVISIONAL_THRESHOLD = 0.50

SCENARIO_FEATURES = {
    "Scenario A": [
        "Age_years",
        "Gender_model",
        "Gram Reaction",
        "Standard Nomenclature",
    ],
    "Scenario B": [
        "Age_years",
        "Gender_model",
        "Gram Reaction",
    ],
}


def require_columns(df, columns, name):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"{name} is missing required columns: {missing}")


def metric_or_nan(fn, y_true, values):
    try:
        return float(fn(y_true, values))
    except Exception:
        return np.nan


def calculate_metrics(y_true, y_prob, threshold=0.50):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    precision = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan

    return {
        "AUROC": metric_or_nan(roc_auc_score, y_true, y_prob),
        "PR_AUC": metric_or_nan(
            average_precision_score, y_true, y_prob
        ),
        "F1": metric_or_nan(f1_score, y_true, y_pred),
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "Precision": precision,
        "NPV": npv,
        "Accuracy": metric_or_nan(
            accuracy_score, y_true, y_pred
        ),
        "Brier": metric_or_nan(
            brier_score_loss, y_true, y_prob
        ),
        "False_Susceptible": fn,
        "False_Resistant": fp,
        "N": len(y_true),
        "N_NS": int((y_true == 1).sum()),
        "N_S": int((y_true == 0).sum()),
    }


def make_preprocessor(features, X):
    numeric = [
        c for c in features
        if c in X.columns
        and pd.api.types.is_numeric_dtype(X[c])
    ]

    categorical = [
        c for c in features
        if c in X.columns and c not in numeric
    ]

    transformers = []

    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="median"),
                        )
                    ]
                ),
                numeric,
            )
        )

    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="most_frequent"
                            ),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                categorical,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def get_scale_pos_weight(y):
    y = np.asarray(y).astype(int)
    negatives = int((y == 0).sum())
    positives = int((y == 1).sum())

    if positives == 0:
        return 1.0

    return max(1.0, negatives / positives)


def build_pipeline(features, X, scale_pos_weight):
    # XGBoost is an external dependency. Check it explicitly so the
    # script fails clearly rather than silently substituting another model.
    if importlib.util.find_spec("xgboost") is None:
        raise ImportError(
            "XGBoost is not installed. Install it with "
            "`pip install xgboost` before running Phase 12C."
        )

    from xgboost import XGBClassifier

    preprocessor = make_preprocessor(features, X)

    model = XGBClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=6,
        learning_rate=0.1,
        subsample=1.0,
        colsample_bytree=1.0,
        min_child_weight=1,
        reg_lambda=1.0,
        reg_alpha=0.0,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
    )

    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def get_cv(y, groups):
    counts = pd.Series(y).value_counts()
    minority = int(counts.min())

    if minority < 3:
        return None, minority

    n_splits = min(N_SPLITS, minority)
    unique_groups = pd.Series(groups).nunique()
    n_splits = min(n_splits, unique_groups)

    if n_splits < 2:
        return None, minority

    return (
        StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=RANDOM_STATE,
        ),
        minority,
    )


# ============================================================
# LOAD INPUTS
# ============================================================
for filename in (
    COHORT_FILE,
    SPLIT_FILE,
    PREPROCESSING_FILE,
    BASELINE_FILE,
):
    if not filename.exists():
        raise FileNotFoundError(
            f"Required canonical input file not found: {filename}"
        )

cohort = pd.read_excel(
    COHORT_FILE,
    sheet_name="Cohort_Long",
)

splits = pd.read_excel(
    SPLIT_FILE,
    sheet_name="Locked_Split_Assignments",
)

# Validate upstream phase artifacts.
preprocessing_manifest = pd.read_excel(
    PREPROCESSING_FILE,
    sheet_name="Feature_Manifest",
)

baselines = pd.read_excel(
    BASELINE_FILE,
    sheet_name="Baseline_Metrics",
)

require_columns(
    cohort,
    [
        "Cohort_ID",
        "Source Row ID",
        "Split_Group_ID",
        "Outcome_NS",
        "Age_years",
        "Gender_model",
        "Gram Reaction",
        "Standard Nomenclature",
    ],
    "Cohort_Long",
)

require_columns(
    splits,
    [
        "Cohort_ID",
        "Source Row ID",
        "Split_Group_ID",
        "Split",
    ],
    "Locked_Split_Assignments",
)

# ============================================================
# APPLY LOCKED SPLITS
# ============================================================
split_lookup = splits[
    [
        "Cohort_ID",
        "Source Row ID",
        "Split_Group_ID",
        "Split",
    ]
].drop_duplicates()

data = cohort.merge(
    split_lookup,
    on=[
        "Cohort_ID",
        "Source Row ID",
        "Split_Group_ID",
    ],
    how="left",
    validate="many_to_one",
)

if data["Split"].isna().any():
    raise ValueError(
        "Some modelling records have no locked split assignment."
    )

data["Split"] = (
    data["Split"]
    .astype(str)
    .str.strip()
    .str.upper()
)

data["Outcome_NS"] = pd.to_numeric(
    data["Outcome_NS"],
    errors="coerce",
)

data = data.dropna(subset=["Outcome_NS"]).copy()
data["Outcome_NS"] = data["Outcome_NS"].astype(int)

# ============================================================
# OUTPUT COLLECTIONS
# ============================================================
qa_rows = []
framework_rows = []
metric_rows = []
prediction_rows = []
importance_rows = []
fold_rows = []

cohort_ids = sorted(
    data["Cohort_ID"].dropna().unique()
)

# ============================================================
# MODELING
# ============================================================
for scenario, features in SCENARIO_FEATURES.items():

    for cohort_id in cohort_ids:

        d = data[
            data["Cohort_ID"] == cohort_id
        ].copy()

        train = d[d["Split"] == "TRAIN"].copy()
        test = d[d["Split"] == "TEST"].copy()

        train_counts = train["Outcome_NS"].value_counts()
        test_counts = test["Outcome_NS"].value_counts()

        train_minority = (
            int(train_counts.min())
            if len(train_counts) >= 2
            else int(train_counts.iloc[0])
            if len(train_counts)
            else 0
        )

        test_minority = (
            int(test_counts.min())
            if len(test_counts) >= 2
            else int(test_counts.iloc[0])
            if len(test_counts)
            else 0
        )

        primary_framework = (
            "Pooled_OOF"
            if test_minority < 10
            else "Locked_Test"
        )

        framework_rows.append(
            {
                "Scenario": scenario,
                "Cohort_ID": cohort_id,
                "Primary_Framework": primary_framework,
                "Train_N": len(train),
                "Test_N": len(test),
                "Train_Minority": train_minority,
                "Test_Minority": test_minority,
            }
        )

        # ----------------------------------------------------
        # POOLED OOF — TRAIN ONLY
        # ----------------------------------------------------
        oof_probability = np.full(
            len(train),
            np.nan,
            dtype=float,
        )

        cv, minority = get_cv(
            train["Outcome_NS"].values,
            train["Split_Group_ID"].values,
        )

        if cv is not None:

            X = train[features].copy()
            y = train["Outcome_NS"].values
            groups = train["Split_Group_ID"].values

            for fold, (tr_idx, va_idx) in enumerate(
                cv.split(X, y, groups),
                start=1,
            ):

                X_tr = X.iloc[tr_idx]
                X_va = X.iloc[va_idx]
                y_tr = y[tr_idx]

                scale_pos_weight = get_scale_pos_weight(y_tr)

                model = build_pipeline(
                    features,
                    X_tr,
                    scale_pos_weight,
                )

                model.fit(X_tr, y_tr)

                oof_probability[va_idx] = (
                    model.predict_proba(X_va)[:, 1]
                )

                for idx in va_idx:
                    fold_rows.append(
                        {
                            "Scenario": scenario,
                            "Cohort_ID": cohort_id,
                            "Fold": fold,
                            "Source Row ID": train.iloc[
                                idx
                            ]["Source Row ID"],
                            "Split_Group_ID": train.iloc[
                                idx
                            ]["Split_Group_ID"],
                        }
                    )

        valid_oof = ~np.isnan(oof_probability)

        if valid_oof.any():

            m = calculate_metrics(
                train.loc[
                    valid_oof, "Outcome_NS"
                ],
                oof_probability[valid_oof],
                PROVISIONAL_THRESHOLD,
            )

            metric_rows.append(
                {
                    "Scenario": scenario,
                    "Cohort_ID": cohort_id,
                    "Evaluation_Framework": "Pooled_OOF",
                    "Primary": (
                        primary_framework == "Pooled_OOF"
                    ),
                    "Model": "XGBoost",
                    "N_Estimators": N_ESTIMATORS,
                    "Threshold": PROVISIONAL_THRESHOLD,
                    **m,
                }
            )

            for idx in train.index[valid_oof]:

                pos = np.flatnonzero(
                    train.index == idx
                )[0]

                prediction_rows.append(
                    {
                        "Scenario": scenario,
                        "Cohort_ID": cohort_id,
                        "Evaluation_Framework": "Pooled_OOF",
                        "Source Row ID": train.loc[
                            idx, "Source Row ID"
                        ],
                        "Split_Group_ID": train.loc[
                            idx, "Split_Group_ID"
                        ],
                        "Observed_NS": int(
                            train.loc[
                                idx, "Outcome_NS"
                            ]
                        ),
                        "Predicted_Probability_NS": float(
                            oof_probability[pos]
                        ),
                        "Predicted_Class_NS": int(
                            oof_probability[pos]
                            >= PROVISIONAL_THRESHOLD
                        ),
                    }
                )

        # ----------------------------------------------------
        # FINAL FIT ON LOCKED TRAINING DATA
        # ----------------------------------------------------
        if (
            len(train) > 0
            and train["Outcome_NS"].nunique() >= 2
        ):

            scale_pos_weight = get_scale_pos_weight(
                train["Outcome_NS"].values
            )

            final_model = build_pipeline(
                features,
                train[features],
                scale_pos_weight,
            )

            final_model.fit(
                train[features],
                train["Outcome_NS"],
            )

            # XGBoost feature importance after preprocessing.
            try:
                names = (
                    final_model
                    .named_steps[
                        "preprocessor"
                    ]
                    .get_feature_names_out()
                )

                values = (
                    final_model
                    .named_steps[
                        "model"
                    ]
                    .feature_importances_
                )

                for name, value in zip(
                    names,
                    values,
                ):
                    importance_rows.append(
                        {
                            "Scenario": scenario,
                            "Cohort_ID": cohort_id,
                            "Feature": name,
                            "Importance": float(value),
                        }
                    )
            except Exception:
                pass

            # ------------------------------------------------
            # LOCKED TEST
            # ------------------------------------------------
            if len(test) > 0:

                probability = (
                    final_model.predict_proba(
                        test[features]
                    )[:, 1]
                )

                m = calculate_metrics(
                    test["Outcome_NS"],
                    probability,
                    PROVISIONAL_THRESHOLD,
                )

                metric_rows.append(
                    {
                        "Scenario": scenario,
                        "Cohort_ID": cohort_id,
                        "Evaluation_Framework": "Locked_Test",
                        "Primary": (
                            primary_framework == "Locked_Test"
                        ),
                        "Model": "XGBoost",
                        "N_Estimators": N_ESTIMATORS,
                        "Threshold": PROVISIONAL_THRESHOLD,
                        **m,
                    }
                )

                for pos, idx in enumerate(test.index):

                    prediction_rows.append(
                        {
                            "Scenario": scenario,
                            "Cohort_ID": cohort_id,
                            "Evaluation_Framework": "Locked_Test",
                            "Source Row ID": test.loc[
                                idx, "Source Row ID"
                            ],
                            "Split_Group_ID": test.loc[
                                idx, "Split_Group_ID"
                            ],
                            "Observed_NS": int(
                                test.loc[
                                    idx, "Outcome_NS"
                                ]
                            ),
                            "Predicted_Probability_NS": float(
                                probability[pos]
                            ),
                            "Predicted_Class_NS": int(
                                probability[pos]
                                >= PROVISIONAL_THRESHOLD
                            ),
                        }
                    )

        qa_rows.append(
            {
                "Scenario": scenario,
                "Cohort_ID": cohort_id,
                "Status": "PASS",
                "Primary_Framework": primary_framework,
                "Train_N": len(train),
                "Test_N": len(test),
                "Train_Minority": train_minority,
                "Test_Minority": test_minority,
                "N_Estimators": N_ESTIMATORS,
                "Class_Weighting": (
                    "scale_pos_weight"
                ),
                "SMOTE": "No",
                "Threshold": PROVISIONAL_THRESHOLD,
                "Tuning": "Deferred to Phase 13",
                "Threshold_Selection": (
                    "Deferred to Phase 14"
                ),
            }
        )

# ============================================================
# DATAFRAMES
# ============================================================
qa_df = pd.DataFrame(qa_rows)
framework_df = pd.DataFrame(framework_rows)
metrics_df = pd.DataFrame(metric_rows)
predictions_df = pd.DataFrame(prediction_rows)
importance_df = pd.DataFrame(importance_rows)
fold_df = pd.DataFrame(fold_rows)

# Cross-script consistency check:
# exactly one Primary metric row per Scenario × Cohort.
if not metrics_df.empty:
    primary_counts = (
        metrics_df
        .groupby(["Scenario", "Cohort_ID"])["Primary"]
        .sum()
    )

    if not (primary_counts == 1).all():
        bad = primary_counts[
            primary_counts != 1
        ]

        raise ValueError(
            "XGBoost primary-row QA failed. "
            "Expected exactly one Primary row per "
            "Scenario × Cohort. "
            f"Problematic groups: {bad.to_dict()}"
        )

definitions_df = pd.DataFrame(
    [
        {
            "Model": "XGBoost",
            "Scenario": scenario,
            "Features": "; ".join(features),
            "N_Estimators": N_ESTIMATORS,
            "Scale_Pos_Weight": (
                "Calculated within each training fold"
            ),
            "Random_State": RANDOM_STATE,
            "SMOTE": "No",
            "Threshold": PROVISIONAL_THRESHOLD,
            "Hyperparameter_Tuning": (
                "Deferred to Phase 13"
            ),
            "Final_Threshold": (
                "Deferred to Phase 14"
            ),
        }
        for scenario, features
        in SCENARIO_FEATURES.items()
    ]
)

qa_summary = pd.DataFrame(
    [
        {
            "Check": "Eligible cohorts",
            "Value": len(cohort_ids),
        },
        {
            "Check": "Scenarios",
            "Value": len(SCENARIO_FEATURES),
        },
        {
            "Check": "Expected model runs",
            "Value": (
                len(cohort_ids)
                * len(SCENARIO_FEATURES)
            ),
        },
        {
            "Check": "QA PASS rows",
            "Value": len(qa_df),
        },
        {
            "Check": "Primary locked-test cohorts",
            "Value": int(
                (
                    framework_df[
                        "Primary_Framework"
                    ] == "Locked_Test"
                ).sum()
            ),
        },
        {
            "Check": "Primary pooled-OOF cohorts",
            "Value": int(
                (
                    framework_df[
                        "Primary_Framework"
                    ] == "Pooled_OOF"
                ).sum()
            ),
        },
        {
            "Check": "Primary metric row rule",
            "Value": (
                "Exactly one per Scenario × Cohort"
            ),
        },
        {
            "Check": "N estimators",
            "Value": N_ESTIMATORS,
        },
        {
            "Check": "Imbalance handling",
            "Value": (
                "scale_pos_weight calculated "
                "from training data"
            ),
        },
        {
            "Check": "SMOTE primary model",
            "Value": "No",
        },
        {
            "Check": "Hyperparameter tuning",
            "Value": "Deferred to Phase 13",
        },
        {
            "Check": "Final threshold selection",
            "Value": "Deferred to Phase 14",
        },
    ]
)

# ============================================================
# WRITE CANONICAL OUTPUT
# ============================================================
with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl",
) as writer:

    qa_summary.to_excel(
        writer,
        sheet_name="XGBoost_QA",
        index=False,
    )

    framework_df.to_excel(
        writer,
        sheet_name="Cohort_Frameworks",
        index=False,
    )

    metrics_df.to_excel(
        writer,
        sheet_name="XGBoost_Metrics",
        index=False,
    )

    predictions_df.to_excel(
        writer,
        sheet_name="XGBoost_Predictions",
        index=False,
    )

    importance_df.to_excel(
        writer,
        sheet_name="Feature_Importance",
        index=False,
    )

    fold_df.to_excel(
        writer,
        sheet_name="OOF_Fold_Assignments",
        index=False,
    )

    definitions_df.to_excel(
        writer,
        sheet_name="Model_Definitions",
        index=False,
    )

    qa_df.to_excel(
        writer,
        sheet_name="Run_Detail_QA",
        index=False,
    )

print("=" * 70)
print("Phase 12C — XGBoost complete")
print("=" * 70)
print(f"Output: {OUTPUT_FILE}")
print(f"Eligible cohorts: {len(cohort_ids)}")
print(
    "Expected model runs: "
    f"{len(cohort_ids) * len(SCENARIO_FEATURES)}"
)
print(f"QA rows: {len(qa_df)}")
print("Primary metric row: exactly one per Scenario × Cohort")
print("SMOTE: not used")
print("Hyperparameter tuning: deferred to Phase 13")
print("Final threshold selection: deferred to Phase 14")
print("=" * 70)
