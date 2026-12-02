"""
BSI ML PROJECT — PHASE 9
Locked, group-constrained train/test splitting.

Input
-----
BSI_Modelling_Cohorts.xlsx

Output
------
BSI_Locked_Splits.xlsx

Methodological rules carried forward from the frozen modelling pipeline:
- Split separately within each antibiotic × Gram modelling cohort.
- Target is NS (I/R) = 1; S = 0.
- Candidate repeat-isolate groups and exact duplicate groups are indivisible.
- No row from a non-singleton Split_Group_ID may appear in both train and test.
- Aim for an approximately 15–20% locked test set while preserving class balance.
- Use a deterministic, stratified, group-aware split (random_state fixed).
- Do not fit models or tune hyperparameters here.
- If a cohort is too small for a reliable test minority count, flag it for the frozen
  pooled out-of-fold CV rule rather than manufacturing a better-looking split.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

INPUT_FILE = Path("BSI_Modelling_Cohorts.xlsx")
OUTPUT_FILE = Path("BSI_Locked_Splits.xlsx")
RANDOM_STATE = 2026
TARGET_TEST_FRACTION = 0.20
MIN_TEST_FRACTION = 0.15
MAX_TEST_FRACTION = 0.20


def load_data():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing input: {INPUT_FILE.resolve()}")
    df = pd.read_excel(INPUT_FILE, sheet_name="Cohort_Long")
    required = {
        "Source Row ID", "ACCESSION NUMBER", "Antibiotic", "Gram group",
        "Outcome_NS", "Outcome_label", "Cohort_ID", "Split_Group_ID",
        "Repeat_Candidate_Group", "Exact_Duplicate_Group",
    }
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns in Cohort_Long: {sorted(missing)}")
    return df


def choose_split_sgkf(c, n_splits=5):
    """Choose the SGKF fold closest to 20% test size and cohort class balance."""
    X = np.zeros((len(c), 1))
    y = c["Outcome_NS"].astype(int).to_numpy()
    groups = c["Split_Group_ID"].astype(str).to_numpy()

    # Need at least n_splits distinct groups and enough class support for SGKF.
    n_groups = len(np.unique(groups))
    min_class = int(c["Outcome_NS"].value_counts().min())
    if n_groups < n_splits or min_class < n_splits:
        return None

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    overall_rate = y.mean()
    candidates = []
    for fold_id, (_, test_idx) in enumerate(splitter.split(X, y, groups)):
        n_test = len(test_idx)
        frac = n_test / len(c)
        test_rate = y[test_idx].mean() if n_test else np.nan
        # Primary: 15–20% test fraction. Secondary: class-rate similarity.
        range_penalty = 0 if MIN_TEST_FRACTION <= frac <= MAX_TEST_FRACTION else min(
            abs(frac - MIN_TEST_FRACTION), abs(frac - MAX_TEST_FRACTION)
        )
        score = abs(frac - TARGET_TEST_FRACTION) + 2.0 * abs(test_rate - overall_rate) + 10.0 * range_penalty
        candidates.append((score, fold_id, test_idx, frac, test_rate))
    return min(candidates, key=lambda x: x[0])


def choose_split_exhaustive(c):
    """Deterministic group-level search for small numbers of groups.

    Exhaustive search is used only when there are <5 groups or SGKF cannot be used.
    It minimizes deviation from 20% test size and from the cohort's class proportion,
    with a strong penalty for leaving the 15–20% range when feasible.
    """
    groups = c["Split_Group_ID"].astype(str)
    group_stats = (
        c.assign(_group=groups)
         .groupby("_group", sort=True)["Outcome_NS"]
         .agg(n="size", ns="sum")
    )
    group_names = list(group_stats.index)
    n_groups = len(group_names)
    y = c["Outcome_NS"].astype(int).to_numpy()
    overall_rate = y.mean()
    best = None

    # Enumerate non-empty proper subsets; practical because this branch is only for <5 groups.
    for mask in range(1, (1 << n_groups) - 1):
        selected = {group_names[i] for i in range(n_groups) if mask & (1 << i)}
        test_mask = groups.isin(selected).to_numpy()
        n_test = int(test_mask.sum())
        if n_test == 0 or n_test == len(c):
            continue
        frac = n_test / len(c)
        test_rate = y[test_mask].mean() if n_test else np.nan
        range_penalty = 0 if MIN_TEST_FRACTION <= frac <= MAX_TEST_FRACTION else 1.0
        score = range_penalty * 5.0 + abs(frac - TARGET_TEST_FRACTION) + 2.0 * abs(test_rate - overall_rate)
        # Deterministic tie-break by group names.
        tie = tuple(sorted(selected))
        candidate = (score, frac, abs(test_rate - overall_rate), tie, test_mask)
        if best is None or candidate[:4] < best[:4]:
            best = candidate

    return None if best is None else best[-1]


def split_cohort(c):
    sgkf_result = choose_split_sgkf(c)
    if sgkf_result is not None:
        _, fold_id, test_idx, frac, test_rate = sgkf_result
        test_ids = set(c.iloc[test_idx]["Split_Group_ID"].astype(str))
        method = f"StratifiedGroupKFold_selected_fold_{fold_id}"
    else:
        test_mask = choose_split_exhaustive(c)
        if test_mask is None:
            # Last-resort deterministic group split. This is explicitly flagged;
            # it is not presented as stratified.
            groups = c["Split_Group_ID"].astype(str).drop_duplicates().tolist()
            rng = np.random.default_rng(RANDOM_STATE)
            rng.shuffle(groups)
            target_n = max(1, int(round(len(c) * TARGET_TEST_FRACTION)))
            selected, n = [], 0
            for g in groups:
                if n < target_n:
                    selected.append(g)
                    n += int((c["Split_Group_ID"].astype(str) == g).sum())
            test_ids = set(selected)
            method = "Deterministic_group_split_fallback_NOT_stratified"
        else:
            test_ids = set(c.loc[test_mask, "Split_Group_ID"].astype(str))
            method = "Exhaustive_group_search"

    assignment = np.where(c["Split_Group_ID"].astype(str).isin(test_ids), "TEST", "TRAIN")
    return assignment, method


def main():
    df = load_data().copy()
    df["Split_Group_ID"] = df["Split_Group_ID"].astype(str)
    df["Outcome_NS"] = pd.to_numeric(df["Outcome_NS"], errors="raise").astype(int)

    assignments = []
    summary = []
    group_check = []

    for cohort_id, c in df.groupby("Cohort_ID", sort=True):
        c = c.copy()
        assignment, method = split_cohort(c)
        c["Split"] = assignment
        assignments.append(c)

        train = c[c["Split"] == "TRAIN"]
        test = c[c["Split"] == "TEST"]
        total = len(c)
        train_min = int(train["Outcome_NS"].value_counts().min()) if len(train) and train["Outcome_NS"].nunique() > 1 else 0
        test_min = int(test["Outcome_NS"].value_counts().min()) if len(test) and test["Outcome_NS"].nunique() > 1 else 0
        test_fraction = len(test) / total if total else np.nan
        minority_total = int(c["Outcome_NS"].value_counts().min())

        summary.append({
            "Cohort_ID": cohort_id,
            "Antibiotic": c["Antibiotic"].iloc[0],
            "Gram group": c["Gram group"].iloc[0],
            "N total": total,
            "N train": len(train),
            "N test": len(test),
            "Test fraction": test_fraction,
            "S total": int((c["Outcome_NS"] == 0).sum()),
            "NS total": int((c["Outcome_NS"] == 1).sum()),
            "S train": int((train["Outcome_NS"] == 0).sum()),
            "NS train": int((train["Outcome_NS"] == 1).sum()),
            "S test": int((test["Outcome_NS"] == 0).sum()),
            "NS test": int((test["Outcome_NS"] == 1).sum()),
            "Minority total": minority_total,
            "Test minority count": test_min,
            "Train minority count": train_min,
            "Split method": method,
            "Pooled_OOF_CV_primary_if_test_minority_lt_10": test_min < 10,
        })

        for group_id, g in c.groupby("Split_Group_ID"):
            splits = g["Split"].unique()
            group_check.append({
                "Cohort_ID": cohort_id,
                "Split_Group_ID": group_id,
                "N records": len(g),
                "N distinct splits": len(splits),
                "Split": splits[0] if len(splits) else None,
                "Repeat_Candidate_Group": g["Repeat_Candidate_Group"].dropna().iloc[0] if g["Repeat_Candidate_Group"].notna().any() else pd.NA,
                "Exact_Duplicate_Group": g["Exact_Duplicate_Group"].dropna().iloc[0] if g["Exact_Duplicate_Group"].notna().any() else pd.NA,
            })

    split_df = pd.concat(assignments, ignore_index=True)
    summary_df = pd.DataFrame(summary)
    group_df = pd.DataFrame(group_check)

    # Hard validation: no split group can cross train/test.
    crossed = group_df.loc[group_df["N distinct splits"] > 1]
    if len(crossed):
        raise AssertionError(f"Split-group leakage detected:\n{crossed}")

    # Every source row must have exactly one split within each cohort.
    if split_df["Split"].isna().any():
        raise AssertionError("Some modelling records have no split assignment.")

    # Explicitly verify the 7 repeat candidate groups remain indivisible.
    repeat = split_df[split_df["Repeat_Candidate_Group"].notna()]
    if len(repeat):
        repeat_cross = repeat.groupby(["Cohort_ID", "Repeat_Candidate_Group"])["Split"].nunique()
        if (repeat_cross > 1).any():
            raise AssertionError("A repeat-isolate candidate group was split across train/test.")

    qa = pd.DataFrame({
        "Check": [
            "Input modelling records",
            "Antibiotic × Gram cohorts",
            "Locked test target fraction",
            "Repeat-isolate candidate groups retained",
            "Repeat-isolate groups split across train/test",
            "Exact duplicate groups split across train/test",
            "Cohorts with test minority <10",
            "Train/test split performed",
            "Model training performed",
            "Hyperparameter tuning performed",
        ],
        "Result": [
            len(df),
            df["Cohort_ID"].nunique(),
            "Approximately 15–20% per cohort; constrained by group structure",
            int(df["Repeat_Candidate_Group"].nunique(dropna=True)),
            int((group_df.loc[group_df["Repeat_Candidate_Group"].notna(), "N distinct splits"] > 1).sum()),
            int((group_df.loc[group_df["Exact_Duplicate_Group"].notna(), "N distinct splits"] > 1).sum()),
            int(summary_df["Pooled_OOF_CV_primary_if_test_minority_lt_10"].sum()),
            "YES",
            "NO",
            "NO",
        ],
    })

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        qa.to_excel(writer, sheet_name="Split_QA", index=False)
        summary_df.to_excel(writer, sheet_name="Split_Summary", index=False)
        split_df.to_excel(writer, sheet_name="Locked_Split_Assignments", index=False)
        group_df.to_excel(writer, sheet_name="Split_Group_Check", index=False)

    print(f"Locked train/test split complete: {OUTPUT_FILE.resolve()}")
    print(f"Cohorts split: {df['Cohort_ID'].nunique()}")
    print(f"Repeat candidate groups retained: {df['Repeat_Candidate_Group'].nunique(dropna=True)}")
    print(f"Cohorts with test minority <10: {summary_df['Pooled_OOF_CV_primary_if_test_minority_lt_10'].sum()}")
    print("No repeat-isolate or exact-duplicate split-group crossed train/test.")


if __name__ == "__main__":
    main()
