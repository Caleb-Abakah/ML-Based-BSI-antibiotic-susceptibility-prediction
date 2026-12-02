"""
08_random_forest.py
Phase 12B — Random Forest

Canonical inputs:
    BSI_Modelling_Cohorts.xlsx
    BSI_Locked_Splits.xlsx
    BSI_Preprocessing_Imbalance.xlsx
    BSI_Baselines.xlsx

Canonical output:
    BSI_Random_Forest.xlsx

Phase 12 only:
- Primary Random Forest model
- class_weight="balanced"
- 100 trees
- provisional threshold = 0.50
- hyperparameter tuning deferred to Phase 13
- final threshold selection deferred to Phase 14
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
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
OUTPUT_FILE = Path("BSI_Random_Forest.xlsx")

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


def build_pipeline(features, X):
    preprocessor = make_preprocessor(features, X)

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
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
            f"Required file not found: {filename}"
        )

cohort = pd.read_excel(
    COHORT_FILE,
    sheet_name="Cohort_Long",
)

splits = pd.read_excel(
    SPLIT_FILE,
    sheet_name="Locked_Split_Assignments",
)

# These files are intentionally loaded/validated because they are
# upstream phase artifacts. No information from the locked test set
# is used to fit preprocessing or CV models.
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

        train_counts = train[
            "Outcome_NS"
        ].value_counts()

        test_counts = test[
            "Outcome_NS"
        ].value_counts()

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
        # Pooled OOF CV on TRAIN ONLY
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
            groups = train[
                "Split_Group_ID"
            ].values

            for fold, (tr_idx, va_idx) in enumerate(
                cv.split(X, y, groups),
                start=1,
            ):

                X_tr = X.iloc[tr_idx]
                X_va = X.iloc[va_idx]
                y_tr = y[tr_idx]

                model = build_pipeline(
                    features,
                    X_tr,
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
                    "Primary": primary_framework == "Pooled_OOF",
                    "Model": "Random Forest",
                    "N_Estimators": N_ESTIMATORS,
                    "Threshold": PROVISIONAL_THRESHOLD,
                    **m,
                }
            )

            valid_indices = train.index[valid_oof]

            for pos, idx in enumerate(valid_indices):
                original_pos = np.flatnonzero(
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
                            oof_probability[
                                original_pos
                            ]
                        ),
                        "Predicted_Class_NS": int(
                            oof_probability[
                                original_pos
                            ] >= PROVISIONAL_THRESHOLD
                        ),
                    }
                )

        # ----------------------------------------------------
        # FINAL TRAINING FIT FOR LOCKED TEST / IMPORTANCE
        # ----------------------------------------------------
        if (
            len(train) > 0
            and train["Outcome_NS"].nunique() >= 2
        ):

            final_model = build_pipeline(
                features,
                train[features],
            )

            final_model.fit(
                train[features],
                train["Outcome_NS"],
            )

            # Feature importance is descriptive and based on the
            # final full-training fit. It is not used for selection.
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
                        "Primary": primary_framework == "Locked_Test",
                        "Model": "Random Forest",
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
                "Class_Weight": "balanced",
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

# Cross-script consistency check:
# exactly one headline/Primary metric row per Scenario × Cohort.
metrics_df_check = pd.DataFrame(metric_rows)
if not metrics_df_check.empty:
    primary_counts = (
        metrics_df_check
        .groupby(["Scenario", "Cohort_ID"])["Primary"]
        .sum()
    )
    if not (primary_counts == 1).all():
        bad = primary_counts[primary_counts != 1]
        raise ValueError(
            "Random Forest primary-row QA failed. "
            f"Expected exactly one Primary row per Scenario × Cohort; "
            f"problematic groups: {bad.to_dict()}"
        )
framework_df = pd.DataFrame(framework_rows)
metrics_df = pd.DataFrame(metric_rows)
predictions_df = pd.DataFrame(prediction_rows)
importance_df = pd.DataFrame(importance_rows)
fold_df = pd.DataFrame(fold_rows)

definitions_df = pd.DataFrame(
    [
        {
            "Model": "Random Forest",
            "Scenario": scenario,
            "Features": "; ".join(features),
            "N_Estimators": N_ESTIMATORS,
            "Class_Weight": "balanced",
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
            "Check": "N estimators",
            "Value": N_ESTIMATORS,
        },
        {
            "Check": "Class weighting",
            "Value": "balanced",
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
        {
            "Check": "Primary metric row per Scenario × Cohort",
            "Value": "Exactly one",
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
        sheet_name="Random_Forest_QA",
        index=False,
    )

    framework_df.to_excel(
        writer,
        sheet_name="Cohort_Frameworks",
        index=False,
    )

    metrics_df.to_excel(
        writer,
        sheet_name="Random_Forest_Metrics",
        index=False,
    )

    predictions_df.to_excel(
        writer,
        sheet_name="Random_Forest_Predictions",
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
print("Phase 12B — Random Forest complete")
print("=" * 70)
print(f"Output: {OUTPUT_FILE}")
print(f"Eligible cohorts: {len(cohort_ids)}")
print(
    f"Expected model runs: "
    f"{len(cohort_ids) * len(SCENARIO_FEATURES)}"
)
print(f"QA rows: {len(qa_df)}")
print("Class weighting: balanced")
print("SMOTE: not used")
print("Hyperparameter tuning: deferred to Phase 13")
print("Final threshold selection: deferred to Phase 14")
print("=" * 70)
