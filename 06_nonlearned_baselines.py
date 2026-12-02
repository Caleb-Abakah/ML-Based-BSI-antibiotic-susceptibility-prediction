from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold

# -----------------------------------------------------------------------------
# Phase 11: Non-learned clinical baselines
#
# Baselines:
#   1. Majority-class baseline
#   2. Local antibiogram baseline
#
# The locked train/test split from Phase 9 is never regenerated or modified.
# For cohorts with test-set minority <10, pooled group-aware OOF CV is the
# primary evaluation framework; the locked test set is supplementary.
# -----------------------------------------------------------------------------

COHORT_FILE = Path("BSI_Modelling_Cohorts.xlsx")
SPLIT_FILE = Path("BSI_Locked_Splits.xlsx")
OUTPUT_FILE = Path("BSI_Baselines.xlsx")

RANDOM_STATE = 42
N_SPLITS_DEFAULT = 5
TEST_MINORITY_OOF_THRESHOLD = 10

# User-defined methodology correction:
# organism-specific P(NS) is used only when the training data contain at least
# 30 isolates for that organism. Otherwise, the antibiotic-specific Gram-group
# training rate is used as the fallback.
MIN_ISOLATES_FOR_ORGANISM_RATE = 30


# -----------------------------------------------------------------------------
# Input validation
# -----------------------------------------------------------------------------
def load_inputs():
    if not COHORT_FILE.exists():
        raise FileNotFoundError(f"Missing cohort file: {COHORT_FILE.resolve()}")
    if not SPLIT_FILE.exists():
        raise FileNotFoundError(f"Missing locked split file: {SPLIT_FILE.resolve()}")

    cohort = pd.read_excel(COHORT_FILE, sheet_name="Cohort_Long")
    splits = pd.read_excel(SPLIT_FILE, sheet_name="Locked_Split_Assignments")

    required_c = {
        "Source Row ID",
        "Standard Nomenclature",
        "Antibiotic",
        "Gram group",
        "Outcome_NS",
        "Cohort_ID",
        "Split_Group_ID",
    }
    required_s = {"Source Row ID", "Cohort_ID", "Split"}

    missing_c = required_c - set(cohort.columns)
    missing_s = required_s - set(splits.columns)
    if missing_c:
        raise KeyError(f"Missing Cohort_Long columns: {sorted(missing_c)}")
    if missing_s:
        raise KeyError(
            f"Missing Locked_Split_Assignments columns: {sorted(missing_s)}"
        )

    cohort["Source Row ID"] = pd.to_numeric(
        cohort["Source Row ID"], errors="raise"
    ).astype(int)
    splits["Source Row ID"] = pd.to_numeric(
        splits["Source Row ID"], errors="raise"
    ).astype(int)
    cohort["Outcome_NS"] = pd.to_numeric(
        cohort["Outcome_NS"], errors="raise"
    ).astype(int)

    if not cohort["Outcome_NS"].isin([0, 1]).all():
        raise ValueError("Outcome_NS must contain only 0=S and 1=NS.")

    # Normalize labels so Train/train/ TRAIN are handled consistently.
    splits["Split"] = splits["Split"].astype("string").str.strip().str.upper()
    bad_split = ~splits["Split"].isin(["TRAIN", "TEST"])
    if bad_split.any():
        bad_values = sorted(splits.loc[bad_split, "Split"].dropna().unique().tolist())
        raise ValueError(f"Unexpected split labels: {bad_values}")

    cohort = cohort.merge(
        splits[["Source Row ID", "Cohort_ID", "Split"]],
        on=["Source Row ID", "Cohort_ID"],
        how="left",
        validate="one_to_one",
    )

    if cohort["Split"].isna().any():
        raise ValueError("Some modelling records have no locked split assignment.")

    # Every repeat/exact-duplicate group must remain entirely within one split.
    bad = cohort.groupby(["Cohort_ID", "Split_Group_ID"])["Split"].nunique() > 1
    if bad.any():
        bad_groups = bad[bad].index.tolist()
        raise ValueError(
            f"A Split_Group_ID appears in both train and test: {bad_groups[:10]}"
        )

    return cohort


# -----------------------------------------------------------------------------
# Evaluation metrics
# -----------------------------------------------------------------------------
def _safe_metric(fn, *args):
    try:
        return float(fn(*args))
    except ValueError:
        return np.nan


def metrics(y, pred, prob):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    prob = np.asarray(prob, dtype=float)

    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())

    d = lambda a, b: a / b if b else np.nan

    return {
        "N": len(y),
        "S_actual": int((y == 0).sum()),
        "NS_actual": int((y == 1).sum()),
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Accuracy": d(tp + tn, len(y)),
        "Sensitivity": d(tp, tp + fn),
        "Specificity": d(tn, tn + fp),
        "Precision": d(tp, tp + fp),
        "NPV": d(tn, tn + fn),
        "F1": d(2 * tp, 2 * tp + fp + fn),
        "False_Susceptible_Rate": d(fn, tp + fn),
        "False_Resistant_Rate": d(fp, tn + fp),
        "AUROC": _safe_metric(roc_auc_score, y, prob),
        "PR_AUC": _safe_metric(average_precision_score, y, prob),
        "Brier_Score": _safe_metric(brier_score_loss, y, prob),
    }


# -----------------------------------------------------------------------------
# Baseline prediction functions
# -----------------------------------------------------------------------------
def majority_predict(train, target):
    """Predict the training-set NS prevalence for every target record."""
    rate = float(train["Outcome_NS"].mean())
    cls = int(rate >= 0.5)
    return np.full(len(target), rate), np.full(len(target), cls, dtype=int)


def antibiogram_predict(train, target, return_audit=False, cohort_id=None, fold=None):
    """Predict using organism-specific training rates with a Gram-group fallback.

    The data are already restricted to one antibiotic x Gram-group cohort.
    Therefore, the cohort-wide training P(NS) is the antibiotic-specific
    Gram-group fallback rate.
    """
    gram_group_rate = float(train["Outcome_NS"].mean())

    counts = (
        train.groupby("Standard Nomenclature", dropna=False)["Outcome_NS"]
        .size()
    )
    rates = (
        train.groupby("Standard Nomenclature", dropna=False)["Outcome_NS"]
        .mean()
    )

    reliable = rates[counts >= MIN_ISOLATES_FOR_ORGANISM_RATE].to_dict()

    organism = target["Standard Nomenclature"]
    p = organism.map(reliable).fillna(gram_group_rate).astype(float)
    pred = (p.to_numpy() >= 0.5).astype(int)

    audit = None
    if return_audit:
        audit_rows = []
        target_organisms = pd.Series(organism).drop_duplicates().tolist()
        for org in target_organisms:
            if pd.isna(org):
                n_train = int(train["Standard Nomenclature"].isna().sum())
                ns_train = int(
                    train.loc[train["Standard Nomenclature"].isna(), "Outcome_NS"].sum()
                )
                label = "Missing organism"
                organism_rate = np.nan
            else:
                mask = train["Standard Nomenclature"].eq(org)
                n_train = int(mask.sum())
                ns_train = int(train.loc[mask, "Outcome_NS"].sum())
                organism_rate = float(ns_train / n_train) if n_train else np.nan
                label = str(org)

            use_organism = n_train >= MIN_ISOLATES_FOR_ORGANISM_RATE
            selected_rate = organism_rate if use_organism else gram_group_rate
            source = (
                "Organism-specific training rate"
                if use_organism
                else "Gram-group training fallback"
            )

            audit_rows.append(
                {
                    "Cohort_ID": cohort_id,
                    "Fold": fold,
                    "Standard Nomenclature": label,
                    "Training_Isolates": n_train,
                    "Training_NS": ns_train,
                    "Organism_NS_Rate": organism_rate,
                    "Gram_Group_NS_Rate": gram_group_rate,
                    "Minimum_Isolates_Required": MIN_ISOLATES_FOR_ORGANISM_RATE,
                    "Rate_Source": source,
                    "Selected_NS_Rate": selected_rate,
                }
            )
        audit = audit_rows

    if return_audit:
        return p.to_numpy(), pred, audit
    return p.to_numpy(), pred


# -----------------------------------------------------------------------------
# Group-aware stratified fold assignment
# -----------------------------------------------------------------------------
def folds_group_stratified(train):
    """Use the same StratifiedGroupKFold scheme as Phases 12–14."""
    y = train["Outcome_NS"].astype(int).to_numpy()
    minority = int(min(y.sum(), (y == 0).sum()))
    k = min(N_SPLITS_DEFAULT, minority)
    if k < 2:
        return None, k

    fids = np.full(len(train), -1, dtype=int)
    sgkf = StratifiedGroupKFold(
        n_splits=k,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    groups = train["Split_Group_ID"].astype(str).to_numpy()

    for fold, (_, va) in enumerate(
        sgkf.split(np.zeros(len(train)), y, groups)
    ):
        fids[va] = fold

    if (fids < 0).any():
        raise ValueError("Some training records were not assigned to an OOF fold.")
    if len(np.unique(fids)) != k:
        raise ValueError(f"Expected {k} OOF folds but found {len(np.unique(fids))}.")

    return fids, k


# -----------------------------------------------------------------------------
# Main analysis
# -----------------------------------------------------------------------------
def main():
    cohort = load_inputs()

    metric_rows = []
    pred_rows = []
    qa_rows = []
    fold_rows = []
    antibiogram_audit_rows = []

    for cid, c in cohort.groupby("Cohort_ID", sort=False):
        c = c.copy()
        train = c[c["Split"] == "TRAIN"].copy()
        test = c[c["Split"] == "TEST"].copy()

        if train.empty or test.empty:
            raise ValueError(f"{cid}: locked split must contain both TRAIN and TEST records.")

        train_min = int(
            min(train["Outcome_NS"].sum(), (train["Outcome_NS"] == 0).sum())
        )
        test_min = int(
            min(test["Outcome_NS"].sum(), (test["Outcome_NS"] == 0).sum())
        )

        primary_oof = test_min < TEST_MINORITY_OOF_THRESHOLD
        methods = [
            ("Majority_Class", majority_predict),
            ("Local_Antibiogram", antibiogram_predict),
        ]

        if primary_oof:
            fids, k = folds_group_stratified(train)
            if fids is None:
                raise ValueError(
                    f"{cid}: insufficient training minority class for pooled OOF CV."
                )

            for group_id, fold in zip(train["Split_Group_ID"], fids):
                fold_rows.append(
                    {
                        "Cohort_ID": cid,
                        "Split_Group_ID": group_id,
                        "Fold": int(fold),
                    }
                )

            for name, fn in methods:
                oof_prob = np.full(len(train), np.nan)
                oof_pred = np.full(len(train), -1, dtype=int)

                for fold in range(k):
                    train_idx = np.where(fids != fold)[0]
                    valid_idx = np.where(fids == fold)[0]
                    fold_train = train.iloc[train_idx]
                    fold_valid = train.iloc[valid_idx]

                    if name == "Local_Antibiogram":
                        p, z, audit = fn(
                            fold_train,
                            fold_valid,
                            return_audit=True,
                            cohort_id=cid,
                            fold=fold,
                        )
                        antibiogram_audit_rows.extend(audit)
                    else:
                        p, z = fn(fold_train, fold_valid)

                    oof_prob[valid_idx] = p
                    oof_pred[valid_idx] = z

                if np.isnan(oof_prob).any() or (oof_pred < 0).any():
                    raise ValueError(f"{cid} / {name}: incomplete OOF predictions.")

                m = metrics(train["Outcome_NS"], oof_pred, oof_prob)
                m.update(
                    {
                        "Cohort_ID": cid,
                        "Antibiotic": c["Antibiotic"].iloc[0],
                        "Gram group": c["Gram group"].iloc[0],
                        "Method": name,
                        "Evaluation_Framework": "Pooled OOF CV",
                        "Primary": True,
                        "Test_Minority": test_min,
                        "Training_Minority": train_min,
                        "OOF_Folds": k,
                        "Antibiogram_Training_Only": name == "Local_Antibiogram",
                    }
                )
                metric_rows.append(m)

                for sid, y, p, z in zip(
                    train["Source Row ID"],
                    train["Outcome_NS"],
                    oof_prob,
                    oof_pred,
                ):
                    pred_rows.append(
                        {
                            "Cohort_ID": cid,
                            "Antibiotic": c["Antibiotic"].iloc[0],
                            "Gram group": c["Gram group"].iloc[0],
                            "Source Row ID": sid,
                            "Split": "Train",
                            "Split_Group_ID": train.iloc[np.where(train["Source Row ID"].to_numpy() == sid)[0][0]]["Split_Group_ID"],
                            "OOF_Fold": int(fids[np.where(train["Source Row ID"].to_numpy() == sid)[0][0]]),
                            "Evaluation_Framework": "Pooled OOF CV",
                            "Method": name,
                            "Outcome_NS": int(y),
                            "Predicted_Probability_NS": float(p),
                            "Predicted_NS": int(z),
                        }
                    )

                # Supplementary locked-test evaluation. The baseline is fit
                # using the complete locked training partition only.
                if name == "Local_Antibiogram":
                    p, z, audit = fn(
                        train,
                        test,
                        return_audit=True,
                        cohort_id=cid,
                        fold="LOCKED_TRAIN",
                    )
                    antibiogram_audit_rows.extend(audit)
                else:
                    p, z = fn(train, test)

                m = metrics(test["Outcome_NS"], z, p)
                m.update(
                    {
                        "Cohort_ID": cid,
                        "Antibiotic": c["Antibiotic"].iloc[0],
                        "Gram group": c["Gram group"].iloc[0],
                        "Method": name,
                        "Evaluation_Framework": "Locked test set (supplementary)",
                        "Primary": False,
                        "Test_Minority": test_min,
                        "Training_Minority": train_min,
                        "OOF_Folds": k,
                        "Antibiogram_Training_Only": name == "Local_Antibiogram",
                    }
                )
                metric_rows.append(m)

                for sid, y, p_i, z_i in zip(
                    test["Source Row ID"], test["Outcome_NS"], p, z
                ):
                    pred_rows.append(
                        {
                            "Cohort_ID": cid,
                            "Antibiotic": c["Antibiotic"].iloc[0],
                            "Gram group": c["Gram group"].iloc[0],
                            "Source Row ID": sid,
                            "Split": "Test",
                            "Split_Group_ID": test.loc[test["Source Row ID"].eq(sid), "Split_Group_ID"].iloc[0],
                            "OOF_Fold": np.nan,
                            "Evaluation_Framework": "Locked test set (supplementary)",
                            "Method": name,
                            "Outcome_NS": int(y),
                            "Predicted_Probability_NS": float(p_i),
                            "Predicted_NS": int(z_i),
                        }
                    )

        else:
            for name, fn in methods:
                if name == "Local_Antibiogram":
                    p, z, audit = fn(
                        train,
                        test,
                        return_audit=True,
                        cohort_id=cid,
                        fold="LOCKED_TRAIN",
                    )
                    antibiogram_audit_rows.extend(audit)
                else:
                    p, z = fn(train, test)

                m = metrics(test["Outcome_NS"], z, p)
                m.update(
                    {
                        "Cohort_ID": cid,
                        "Antibiotic": c["Antibiotic"].iloc[0],
                        "Gram group": c["Gram group"].iloc[0],
                        "Method": name,
                        "Evaluation_Framework": "Locked test set",
                        "Primary": True,
                        "Test_Minority": test_min,
                        "Training_Minority": train_min,
                        "OOF_Folds": np.nan,
                        "Antibiogram_Training_Only": name == "Local_Antibiogram",
                    }
                )
                metric_rows.append(m)

                for sid, y, p_i, z_i in zip(
                    test["Source Row ID"], test["Outcome_NS"], p, z
                ):
                    pred_rows.append(
                        {
                            "Cohort_ID": cid,
                            "Antibiotic": c["Antibiotic"].iloc[0],
                            "Gram group": c["Gram group"].iloc[0],
                            "Source Row ID": sid,
                            "Split": "Test",
                            "Split_Group_ID": test.loc[test["Source Row ID"].eq(sid), "Split_Group_ID"].iloc[0],
                            "OOF_Fold": np.nan,
                            "Evaluation_Framework": "Locked test set",
                            "Method": name,
                            "Outcome_NS": int(y),
                            "Predicted_Probability_NS": float(p_i),
                            "Predicted_NS": int(z_i),
                        }
                    )

        qa_rows.append(
            {
                "Cohort_ID": cid,
                "Antibiotic": c["Antibiotic"].iloc[0],
                "Gram group": c["Gram group"].iloc[0],
                "N_total": len(c),
                "N_train": len(train),
                "N_test": len(test),
                "Train_S": int((train["Outcome_NS"] == 0).sum()),
                "Train_NS": int((train["Outcome_NS"] == 1).sum()),
                "Test_S": int((test["Outcome_NS"] == 0).sum()),
                "Test_NS": int((test["Outcome_NS"] == 1).sum()),
                "Train_Minority": train_min,
                "Test_Minority": test_min,
                "Primary_Framework": "Pooled OOF CV" if primary_oof else "Locked test set",
            }
        )

    metrics_df = pd.DataFrame(metric_rows)
    pred_df = pd.DataFrame(pred_rows)
    qa_df = pd.DataFrame(qa_rows)
    fold_df = pd.DataFrame(fold_rows)
    antibiogram_df = pd.DataFrame(antibiogram_audit_rows)

    definitions = pd.DataFrame(
        {
            "Method": ["Majority_Class", "Local_Antibiogram"],
            "Definition": [
                "Training-set majority outcome; probability equals training NS prevalence.",
                f"Organism-specific training P(NS) when the organism has >= {MIN_ISOLATES_FOR_ORGANISM_RATE} training isolates; otherwise use the antibiotic-specific Gram-group training P(NS).",
            ],
            "Hard_Prediction_Rule": [
                "P(NS) >= 0.50 -> NS; otherwise S.",
                "P(NS) >= 0.50 -> NS; otherwise S.",
            ],
            "Training_Data_Only": ["YES", "YES"],
            "OOF_Recomputed_Per_Fold": ["YES", "YES"],
            "Test_Data_Used_To_Compute_Baseline": ["NO", "NO"],
        }
    )

    qa_summary = pd.DataFrame(
        {
            "Check": [
                "Eligible cohorts processed",
                "Primary locked-test cohorts",
                "Primary pooled-OOF cohorts",
                "Training minority <3 cohorts",
                "Split-group violations",
                "Local antibiogram used test data",
                "ML models trained",
                "Locked split modified",
                "Pooled OOF splitter",
                "Pooled OOF random state",
                "Pooled OOF fold count",
                "Baseline predictions contain Split_Group_ID",
                "Baseline predictions contain OOF_Fold",
            ],
            "Result": [
                len(qa_df),
                int((qa_df["Test_Minority"] >= TEST_MINORITY_OOF_THRESHOLD).sum()),
                int((qa_df["Test_Minority"] < TEST_MINORITY_OOF_THRESHOLD).sum()),
                int((qa_df["Train_Minority"] < 3).sum()),
                0,
                "NO",
                "NO",
                "NO",
                "StratifiedGroupKFold",
                RANDOM_STATE,
                "min(5, training minority)",
                "YES",
                "YES",
            ],
        }
    )

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        qa_summary.to_excel(writer, sheet_name="Baseline_QA", index=False)
        qa_df.to_excel(writer, sheet_name="Cohort_Frameworks", index=False)
        metrics_df.to_excel(writer, sheet_name="Baseline_Metrics", index=False)
        pred_df.to_excel(writer, sheet_name="Baseline_Predictions", index=False)
        definitions.to_excel(writer, sheet_name="Baseline_Definitions", index=False)
        fold_df.to_excel(writer, sheet_name="OOF_Fold_Assignments", index=False)
        antibiogram_df.to_excel(writer, sheet_name="Antibiogram_Audit", index=False)

    print(f"Phase 11 complete: {OUTPUT_FILE.resolve()}")
    print(f"Eligible cohorts processed: {len(qa_df)}")
    print(
        "Primary locked-test cohorts: "
        f"{int((qa_df['Test_Minority'] >= TEST_MINORITY_OOF_THRESHOLD).sum())}"
    )
    print(
        "Primary pooled-OOF cohorts: "
        f"{int((qa_df['Test_Minority'] < TEST_MINORITY_OOF_THRESHOLD).sum())}"
    )
    print("Majority-class and local-antibiogram baselines completed.")
    print("AUROC, PR-AUC and Brier score included where mathematically defined.")
    print("No ML models trained and no locked split modified.")


if __name__ == "__main__":
    main()
