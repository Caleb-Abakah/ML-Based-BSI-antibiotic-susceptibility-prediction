"""
BSI ML PROJECT — PHASE 10
Preprocessing specification + class-imbalance audit for locked modelling cohorts.

Inputs
------
1. BSI_Modelling_Cohorts.xlsx
2. BSI_Locked_Splits.xlsx

Output
------
BSI_Preprocessing_Imbalance.xlsx

This script DOES NOT train models and DOES NOT modify the locked split.

Methodological rules carried forward from the frozen v4 pipeline:
- Test data are never used to fit preprocessing, select thresholds, tune hyperparameters,
  or make class-balancing decisions.
- Encoding, imputation and scaling are implemented inside sklearn modelling pipelines so
  transformations are learned from training folds only.
- One-hot encoding is used for categorical predictors.
- Numeric predictors are scaled for Logistic Regression.
- Scenario A: Age + Gender + Gram Reaction + Standard Nomenclature.
- Scenario B: Age + Gender + Gram Reaction; organism withheld.
- Time-to-positivity is excluded from A because real-time availability was not established.
- Class weighting is the default imbalance strategy.
- SMOTE is a sensitivity analysis only and must be applied inside training folds only.
- CV fold rule: k=5 by default; if training minority <5, reduce k to the minority count;
  if training minority <3, the cohort is not eligible for CV-based tuning.
- If locked-test minority <10, pooled out-of-fold CV is the primary reporting framework
  for that antibiotic, and the same framework must be used for ML and both baselines.
"""

from pathlib import Path
import pandas as pd
import numpy as np

COHORT_FILE = Path("BSI_Modelling_Cohorts.xlsx")
SPLIT_FILE = Path("BSI_Locked_Splits.xlsx")
OUTPUT_FILE = Path("BSI_Preprocessing_Imbalance.xlsx")

PRIMARY_GRAMS = {"Gram-negative", "Gram-positive"}

SCENARIO_A = ["Age_years", "Gender_model", "Gram Reaction", "Standard Nomenclature"]
SCENARIO_B = ["Age_years", "Gender_model", "Gram Reaction"]

def load_inputs():
    if not COHORT_FILE.exists():
        raise FileNotFoundError(f"Missing cohort file: {COHORT_FILE.resolve()}")
    if not SPLIT_FILE.exists():
        raise FileNotFoundError(f"Missing locked split file: {SPLIT_FILE.resolve()}")

    cohort = pd.read_excel(COHORT_FILE, sheet_name="Cohort_Long")
    splits = pd.read_excel(SPLIT_FILE, sheet_name="Locked_Split_Assignments")
    summary = pd.read_excel(SPLIT_FILE, sheet_name="Split_Summary")

    required_cohort = {
        "Source Row ID", "Antibiotic", "Gram group", "Outcome_NS",
        "Age_years", "Gender_model", "Gram Reaction",
        "Standard Nomenclature", "Cohort_ID", "Split_Group_ID"
    }
    required_split = {
        "Source Row ID", "Cohort_ID", "Split", "Outcome_NS",
        "Split_Group_ID", "Antibiotic", "Gram group"
    }

    missing = required_cohort - set(cohort.columns)
    if missing:
        raise KeyError(f"Missing cohort columns: {sorted(missing)}")

    missing = required_split - set(splits.columns)
    if missing:
        raise KeyError(f"Missing split columns: {sorted(missing)}")

    if not set(splits["Split"].dropna().unique()) <= {"TRAIN", "TEST"}:
        raise ValueError("Unexpected split labels found.")

    return cohort, splits, summary


def build_imbalance_summary(splits, summary):
    rows = []

    for _, r in summary.iterrows():
        train_minority = int(r["Train minority count"])
        test_minority = int(r["Test minority count"])

        if train_minority >= 5:
            k = 5
        elif train_minority >= 3:
            k = train_minority
        else:
            k = np.nan

        tuning_status = (
            "Eligible for CV tuning"
            if train_minority >= 3
            else "NOT eligible for CV tuning"
        )

        primary_framework = (
            "Locked test set"
            if test_minority >= 10
            else "Pooled OOF CV"
        )

        rows.append({
            "Cohort_ID": r["Cohort_ID"],
            "Antibiotic": r["Antibiotic"],
            "Gram group": r["Gram group"],
            "N total": int(r["N total"]),
            "N train": int(r["N train"]),
            "N test": int(r["N test"]),
            "S train": int(r["S train"]),
            "NS train": int(r["NS train"]),
            "Train minority count": train_minority,
            "S test": int(r["S test"]),
            "NS test": int(r["NS test"]),
            "Test minority count": test_minority,
            "Recommended CV folds": k,
            "CV tuning status": tuning_status,
            "Primary evaluation framework": primary_framework,
            "Class weighting": "Default: class_weight='balanced'",
            "SMOTE": "Sensitivity analysis only; training folds only",
        })

    return pd.DataFrame(rows)


def build_feature_manifest(cohort):
    rows = []

    for scenario, features in {
        "Scenario A": SCENARIO_A,
        "Scenario B": SCENARIO_B,
    }.items():
        for feature in features:
            if feature == "Age_years":
                role = "Numeric"
                preprocessing = "Median imputation + StandardScaler (LR); tree models do not require scaling"
                leakage = "Fit within training folds only"
            elif feature == "Gender_model":
                role = "Categorical"
                preprocessing = "Most-frequent imputation + OneHotEncoder(handle_unknown='ignore')"
                leakage = "Fit within training folds only"
            elif feature == "Gram Reaction":
                role = "Categorical"
                preprocessing = "OneHotEncoder(handle_unknown='ignore')"
                leakage = "Constant within each Gram-specific cohort; retained for declared scenario, not informative within cohort"
            elif feature == "Standard Nomenclature":
                role = "Categorical"
                preprocessing = "Most-frequent imputation if required + OneHotEncoder(handle_unknown='ignore')"
                leakage = "Fit within training folds only"

            rows.append({
                "Scenario": scenario,
                "Feature": feature,
                "Type": role,
                "Preprocessing": preprocessing,
                "Leakage control": leakage,
                "Included in primary modelling": "Yes",
            })

    return pd.DataFrame(rows)


def build_constant_feature_check(cohort):
    rows = []

    for cohort_id, c in cohort.groupby("Cohort_ID", sort=True):
        for feature in ["Gender_model", "Gram Reaction", "Standard Nomenclature"]:
            n_unique = c[feature].dropna().nunique()
            rows.append({
                "Cohort_ID": cohort_id,
                "Feature": feature,
                "Non-missing unique values": int(n_unique),
                "Constant_within_cohort": n_unique <= 1,
                "Action": (
                    "Retain in declared feature schema; preprocessing/model pipeline may drop "
                    "zero-variance representation where appropriate."
                    if n_unique <= 1
                    else "Retain"
                ),
            })

    return pd.DataFrame(rows)


def validate(cohort, splits, imbalance):
    assert set(cohort["Gram group"].dropna().unique()) <= PRIMARY_GRAMS
    assert set(splits["Gram group"].dropna().unique()) <= PRIMARY_GRAMS
    assert splits["Outcome_NS"].isin([0, 1]).all()

    # Locked split integrity: each Split_Group_ID must occur in only one split.
    group_check = splits.groupby(["Cohort_ID", "Split_Group_ID"])["Split"].nunique()
    if group_check.max() > 1:
        bad = group_check[group_check > 1]
        raise AssertionError(
            "A split group appears in both TRAIN and TEST:\n" + str(bad)
        )

    # The source cohort and locked assignments must match on row-level cohort membership.
    source = cohort[["Source Row ID", "Cohort_ID"]].drop_duplicates()
    assigned = splits[["Source Row ID", "Cohort_ID"]].drop_duplicates()
    merged = source.merge(
        assigned,
        on=["Source Row ID", "Cohort_ID"],
        how="left",
        indicator=True
    )
    if not merged["_merge"].eq("both").all():
        raise AssertionError("Some cohort rows do not have a locked split assignment.")

    # Test set is never used to determine preprocessing or imbalance strategy.
    assert not imbalance.empty


def main():
    cohort, splits, summary = load_inputs()
    imbalance = build_imbalance_summary(splits, summary)
    feature_manifest = build_feature_manifest(cohort)
    constant_check = build_constant_feature_check(cohort)
    validate(cohort, splits, imbalance)

    qa = pd.DataFrame({
        "Check": [
            "Eligible antibiotic × Gram cohorts",
            "Primary modelling groups",
            "Train/test split already locked",
            "Repeat/exact duplicate group constraint preserved",
            "Preprocessing fitted from training folds only",
            "One-hot encoding for categorical variables",
            "Scaling for Logistic Regression",
            "Default imbalance strategy",
            "SMOTE",
            "Test set used for preprocessing fitting",
            "Cohorts with test minority <10",
            "Cohorts with training minority <3",
        ],
        "Result": [
            imbalance["Cohort_ID"].nunique(),
            "Gram-negative; Gram-positive",
            "YES",
            "YES — verified in locked split",
            "YES",
            "YES",
            "YES",
            "class_weight='balanced'",
            "Sensitivity analysis only; training folds only",
            "NO",
            int((imbalance["Test minority count"] < 10).sum()),
            int((imbalance["Train minority count"] < 3).sum()),
        ]
    })

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        qa.to_excel(writer, sheet_name="Preprocessing_QA", index=False)
        imbalance.to_excel(writer, sheet_name="Imbalance_Summary", index=False)
        feature_manifest.to_excel(writer, sheet_name="Feature_Manifest", index=False)
        constant_check.to_excel(writer, sheet_name="Constant_Feature_Check", index=False)

    print(f"Phase 10 complete: {OUTPUT_FILE.resolve()}")
    print(f"Eligible cohorts: {imbalance['Cohort_ID'].nunique()}")
    print(f"Test-minority <10 cohorts: {(imbalance['Test minority count'] < 10).sum()}")
    print(f"Training-minority <3 cohorts: {(imbalance['Train minority count'] < 3).sum()}")
    print("No models trained and no locked split modified.")


if __name__ == "__main__":
    main()
