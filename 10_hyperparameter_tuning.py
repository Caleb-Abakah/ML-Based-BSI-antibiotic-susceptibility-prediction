"""
10_hyperparameter_tuning.py
Phase 13 — Hyperparameter Tuning

Canonical inputs:
    BSI_Modelling_Cohorts.xlsx
    BSI_Locked_Splits.xlsx
    BSI_Preprocessing_Imbalance.xlsx
    BSI_Baselines.xlsx

Canonical output:
    BSI_Hyperparameter_Tuning.xlsx

Methodological rules:
- Locked test observations are NEVER used for hyperparameter selection.
- Tuning uses TRAIN data only.
- Split_Group_ID is preserved with StratifiedGroupKFold.
- Preprocessing is fitted inside each CV training fold.
- Primary selection criterion: highest mean CV AUROC.
- Tie-breaker: highest mean CV PR-AUC.
- Final threshold selection is deferred to Phase 14.
- The primary imbalance strategy remains class weighting / scale_pos_weight.
- SMOTE is not used in the primary tuning workflow.

Search spaces are intentionally compact and fixed before execution.
"""

from pathlib import Path
import warnings
import itertools
import importlib.util

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

# ============================================================
# CANONICAL FILES
# ============================================================
COHORT_FILE = Path("BSI_Modelling_Cohorts.xlsx")
SPLIT_FILE = Path("BSI_Locked_Splits.xlsx")
PREPROCESSING_FILE = Path("BSI_Preprocessing_Imbalance.xlsx")
BASELINE_FILE = Path("BSI_Baselines.xlsx")
OUTPUT_FILE = Path("BSI_Hyperparameter_Tuning.xlsx")

RANDOM_STATE = 42
N_SPLITS = 5

# ============================================================
# LOCKED SEARCH SPACES
# ============================================================
# Computationally optimized, explicitly declared search spaces.
# These preserve meaningful low/medium/high model-complexity choices while
# avoiding the original exhaustive grid (~29,250 CV fits).
# Expected configurations per model: LR=3, RF=8, XGB=8.
LR_GRID = {
    "C": [0.1, 1.0, 10.0],
}

RF_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt"],
}

XGB_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [3, 6],
    "learning_rate": [0.05, 0.1],
    "min_child_weight": [1],
    "subsample": [0.8],
    "colsample_bytree": [0.8],
}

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

SEARCH_GRIDS = {
    "Logistic Regression": LR_GRID,
    "Random Forest": RF_GRID,
    "XGBoost": XGB_GRID,
}


# ============================================================
# HELPERS
# ============================================================
def require_columns(df, columns, name):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(
            f"{name} is missing required columns: {missing}"
        )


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
                        ),
                        (
                            "scaler",
                            StandardScaler(),
                        ),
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
    n_s = int((y == 0).sum())
    n_ns = int((y == 1).sum())

    if n_ns == 0:
        return 1.0

    return max(1.0, n_s / n_ns)


def build_model(model_name, features, X, params, y):
    preprocessor = make_preprocessor(features, X)

    if model_name == "Logistic Regression":
        estimator = LogisticRegression(
            C=params["C"],
            solver="lbfgs",
            penalty="l2",
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )

    elif model_name == "Random Forest":
        estimator = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=2,
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    elif model_name == "XGBoost":
        if importlib.util.find_spec("xgboost") is None:
            raise ImportError(
                "XGBoost is not installed. "
                "Install it with: pip install xgboost"
            )

        from xgboost import XGBClassifier

        estimator = XGBClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            min_child_weight=params["min_child_weight"],
            subsample=params["subsample"],
            colsample_bytree=params["colsample_bytree"],
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=get_scale_pos_weight(y),
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )


def get_cv(y, groups):
    counts = pd.Series(y).value_counts()

    if len(counts) < 2:
        return None

    minority = int(counts.min())

    if minority < 3:
        return None

    n_splits = min(N_SPLITS, minority)
    n_splits = min(
        n_splits,
        pd.Series(groups).nunique(),
    )

    if n_splits < 2:
        return None

    return StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )


def parameter_combinations(grid):
    keys = list(grid.keys())
    values = [grid[key] for key in keys]

    for combination in itertools.product(*values):
        yield dict(zip(keys, combination))


def candidate_is_better(candidate, current):
    if current is None:
        return True

    cand_auc = candidate["Mean_AUROC"]
    curr_auc = current["Mean_AUROC"]

    cand_pr = candidate["Mean_PR_AUC"]
    curr_pr = current["Mean_PR_AUC"]

    if np.isnan(cand_auc):
        return False

    if np.isnan(curr_auc):
        return True

    if cand_auc > curr_auc:
        return True

    if np.isclose(cand_auc, curr_auc):
        # On an AUROC tie, prefer a valid PR-AUC over a NaN PR-AUC.
        # If both are valid, use the higher PR-AUC as the tie-breaker.
        if np.isnan(cand_pr):
            return False
        if np.isnan(curr_pr):
            return True
        return cand_pr > curr_pr

    return False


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

# Validate upstream artifacts.
pd.read_excel(
    PREPROCESSING_FILE,
    sheet_name="Feature_Manifest",
)

pd.read_excel(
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

data = data.dropna(
    subset=["Outcome_NS"]
).copy()

data["Outcome_NS"] = data[
    "Outcome_NS"
].astype(int)

cohort_ids = sorted(
    data["Cohort_ID"].dropna().unique()
)

# ============================================================
# TUNING
# ============================================================
all_results = []
best_results = []
qa_rows = []

for scenario, features in SCENARIO_FEATURES.items():

    for cohort_id in cohort_ids:

        cohort_data = data[
            data["Cohort_ID"] == cohort_id
        ].copy()

        # Only TRAIN data is allowed into tuning.
        train = cohort_data[
            cohort_data["Split"] == "TRAIN"
        ].copy()

        y = train["Outcome_NS"].values
        groups = train["Split_Group_ID"].values

        cv = get_cv(y, groups)

        if cv is None:
            qa_rows.append(
                {
                    "Scenario": scenario,
                    "Cohort_ID": cohort_id,
                    "Status": "SKIPPED",
                    "Reason": (
                        "Insufficient training "
                        "minority class/groups "
                        "for CV tuning"
                    ),
                    "Locked_Test_Used": "NO",
                }
            )
            continue

        for model_name, grid in SEARCH_GRIDS.items():

            best = None
            best_params = None
            combination_count = 0

            for params in parameter_combinations(grid):

                combination_count += 1
                fold_auroc = []
                fold_pr_auc = []

                X = train[features]

                for tr_idx, va_idx in cv.split(
                    X,
                    y,
                    groups,
                ):

                    X_tr = X.iloc[tr_idx]
                    X_va = X.iloc[va_idx]
                    y_tr = y[tr_idx]
                    y_va = y[va_idx]

                    model = build_model(
                        model_name,
                        features,
                        X_tr,
                        params,
                        y_tr,
                    )

                    model.fit(
                        X_tr,
                        y_tr,
                    )

                    probability = (
                        model.predict_proba(
                            X_va
                        )[:, 1]
                    )

                    try:
                        fold_auc = roc_auc_score(
                            y_va,
                            probability,
                        )
                    except Exception:
                        fold_auc = np.nan

                    try:
                        fold_pr = (
                            average_precision_score(
                                y_va,
                                probability,
                            )
                        )
                    except Exception:
                        fold_pr = np.nan

                    fold_auroc.append(fold_auc)
                    fold_pr_auc.append(fold_pr)

                valid_auc = [
                    x for x in fold_auroc
                    if not np.isnan(x)
                ]

                valid_pr = [
                    x for x in fold_pr_auc
                    if not np.isnan(x)
                ]

                candidate = {
                    "Scenario": scenario,
                    "Cohort_ID": cohort_id,
                    "Model": model_name,
                    "Combination": combination_count,
                    "Parameters": str(params),
                    "Mean_AUROC": (
                        float(np.mean(valid_auc))
                        if valid_auc else np.nan
                    ),
                    "SD_AUROC": (
                        float(np.std(
                            valid_auc,
                            ddof=1
                        ))
                        if len(valid_auc) > 1
                        else np.nan
                    ),
                    "Mean_PR_AUC": (
                        float(np.mean(valid_pr))
                        if valid_pr else np.nan
                    ),
                    "SD_PR_AUC": (
                        float(np.std(
                            valid_pr,
                            ddof=1
                        ))
                        if len(valid_pr) > 1
                        else np.nan
                    ),
                    "CV_Folds": cv.n_splits,
                    "Training_N": len(train),
                    "Training_Minority": int(
                        pd.Series(y)
                        .value_counts()
                        .min()
                    ),
                }

                all_results.append(candidate)

                if candidate_is_better(
                    candidate,
                    best,
                ):
                    best = candidate
                    best_params = params.copy()

            if best is not None:
                best_results.append(
                    {
                        "Scenario": scenario,
                        "Cohort_ID": cohort_id,
                        "Model": model_name,
                        "Best_Parameters": str(
                            best_params
                        ),
                        "Mean_AUROC": best[
                            "Mean_AUROC"
                        ],
                        "SD_AUROC": best[
                            "SD_AUROC"
                        ],
                        "Mean_PR_AUC": best[
                            "Mean_PR_AUC"
                        ],
                        "SD_PR_AUC": best[
                            "SD_PR_AUC"
                        ],
                        "Selection_Criterion": (
                            "Highest mean CV AUROC; "
                            "mean CV PR-AUC tie-breaker"
                        ),
                        "Locked_Test_Used": "NO",
                    }
                )

            qa_rows.append(
                {
                    "Scenario": scenario,
                    "Cohort_ID": cohort_id,
                    "Model": model_name,
                    "Status": "PASS",
                    "Search_Combinations": combination_count,
                    "CV_Folds": cv.n_splits,
                    "Locked_Test_Used": "NO",
                    "Tuning_Data": "TRAIN only",
                    "Group_Constraint": "Split_Group_ID",
                    "Preprocessing": (
                        "Inside each CV training fold"
                    ),
                    "Threshold_Selection": (
                        "Deferred to Phase 14"
                    ),
                }
            )

# ============================================================
# DATAFRAMES / QA
# ============================================================
all_results_df = pd.DataFrame(all_results)
best_df = pd.DataFrame(best_results)
qa_df = pd.DataFrame(qa_rows)

if not best_df.empty:
    expected_best = (
        len(cohort_ids)
        * len(SCENARIO_FEATURES)
        * 3
    )

    key_cols = ["Scenario", "Cohort_ID", "Model"]
    duplicate_best = best_df.duplicated(key_cols).any()

    if duplicate_best:
        raise ValueError(
            "Duplicate best-parameter rows detected."
        )

    actual_best = len(best_df)
    if actual_best != expected_best:
        expected_keys = {
            (scenario, cohort_id, model_name)
            for cohort_id in cohort_ids
            for scenario in SCENARIO_FEATURES
            for model_name in SEARCH_GRIDS
        }
        actual_keys = set(
            best_df[key_cols]
            .itertuples(index=False, name=None)
        )
        missing_keys = sorted(expected_keys - actual_keys)
        raise ValueError(
            f"Tuning completeness check failed: expected "
            f"{expected_best} best rows but found {actual_best}. "
            f"Missing combinations: {missing_keys[:10]}"
            + (" ..." if len(missing_keys) > 10 else "")
        )

search_space_rows = []

for model_name, grid in SEARCH_GRIDS.items():
    for parameter, values in grid.items():
        search_space_rows.append(
            {
                "Model": model_name,
                "Parameter": parameter,
                "Values": str(values),
                "Number_of_Values": len(values),
            }
        )

search_space_df = pd.DataFrame(
    search_space_rows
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
            "Check": "Models tuned",
            "Value": 3,
        },
        {
            "Check": "Search combinations per model",
            "Value": "LR=3; RF=8; XGBoost=8",
        },
        {
            "Check": "Expected candidate configurations",
            "Value": len(cohort_ids) * len(SCENARIO_FEATURES) * sum(len(list(__import__('itertools').product(*grid.values()))) for grid in SEARCH_GRIDS.values()),
        },
        {
            "Check": "Approximate CV model fits",
            "Value": len(cohort_ids) * len(SCENARIO_FEATURES) * sum(len(list(__import__('itertools').product(*grid.values()))) for grid in SEARCH_GRIDS.values()) * N_SPLITS,
        },
        {
            "Check": "Expected best-parameter combinations",
            "Value": expected_best if not best_df.empty else 0,
        },
        {
            "Check": "Actual best-parameter combinations",
            "Value": len(best_df),
        },
        {
            "Check": "Tuning completeness",
            "Value": (
                "PASS"
                if best_df.empty or len(best_df) == expected_best
                else "FAIL"
            ),
        },
        {
            "Check": "Locked test used for tuning",
            "Value": "NO",
        },
        {
            "Check": "CV method",
            "Value": "StratifiedGroupKFold",
        },
        {
            "Check": "Group variable",
            "Value": "Split_Group_ID",
        },
        {
            "Check": "Primary selection criterion",
            "Value": "Mean CV AUROC",
        },
        {
            "Check": "Tie-breaker",
            "Value": "Mean CV PR-AUC",
        },
        {
            "Check": "Preprocessing leakage",
            "Value": "Prevented by fold-level pipelines",
        },
        {
            "Check": "SMOTE",
            "Value": "Not used",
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
        sheet_name="Tuning_QA",
        index=False,
    )

    best_df.to_excel(
        writer,
        sheet_name="Best_Parameters",
        index=False,
    )

    all_results_df.to_excel(
        writer,
        sheet_name="All_Tuning_Results",
        index=False,
    )

    search_space_df.to_excel(
        writer,
        sheet_name="Search_Spaces",
        index=False,
    )

    qa_df.to_excel(
        writer,
        sheet_name="Run_Detail_QA",
        index=False,
    )

print("=" * 70)
print("Phase 13 — Hyperparameter tuning complete")
print("=" * 70)
print(f"Output: {OUTPUT_FILE}")
print(f"Eligible cohorts: {len(cohort_ids)}")
print("Models: Logistic Regression, Random Forest, XGBoost")
print("Locked test used for tuning: NO")
print("CV: StratifiedGroupKFold")
print("Group constraint: Split_Group_ID")
print("Selection: mean CV AUROC; PR-AUC tie-breaker")
print("Threshold selection: deferred to Phase 14")
print("=" * 70)
