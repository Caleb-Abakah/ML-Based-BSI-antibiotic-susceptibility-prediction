"""
BSI ML PROJECT
Build antibiotic × Gram-specific modelling cohorts from the AST audit.

Inputs
------
1. BSI_Gram_Classified_FINAL.xlsx
   Output of 02_gram_classification.py; this is the row-level analytical dataset.
2. BSI_AST_Audit.xlsx
   Output of 01_phase1_7_ast_audit_v3.py; this is the authoritative eligibility gate.

Outputs
-------
BSI_Modelling_Cohorts.xlsx

Methodological rules carried forward from the frozen modelling pipeline:
- Eligibility is per antibiotic × Gram group.
- Primary bacterial modelling groups are Gram-negative and Gram-positive.
- Fungi / Not applicable are excluded from primary bacterial modelling.
- AST target: S = 0; I/R = 1 (NS).
- Missing/unavailable AST values are excluded from that antibiotic-specific cohort;
  they are NEVER converted to resistance.
- Scenario A: Age + Gender + Gram Reaction + Standard Nomenclature.
- Scenario B: Age + Gender + Gram Reaction, with organism identity withheld.
- Time-to-positivity is not included because real-time availability was not established.
- Scenario C clinical-note keyword features are NOT invented here. The frozen
  pipeline defines Scenario C as exploratory, but no approved keyword dictionary
  was specified in the source methodology. The workbook therefore documents C as
  pending a locked keyword specification rather than silently introducing one.
- Repeat-isolate candidate groups identified in Phase 1–7 are retained and linked
  to a split-group identifier so later train/test splitting can keep such groups
  together. Exact duplicate groups are also kept together.

This script DOES NOT train models or perform train/test splitting.
"""

from pathlib import Path
import re
import hashlib
import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
GRAM_FILE = Path("BSI_Gram_Classified_FINAL.xlsx")
GRAM_SHEET = "Gram Classified Data"
AUDIT_FILE = Path("BSI_AST_Audit.xlsx")
OUTPUT_FILE = Path("BSI_Modelling_Cohorts.xlsx")

MODELLING_GRAM_GROUPS = ["Gram-negative", "Gram-positive"]
VALID_AST = {"S", "I", "R"}

ANTIBIOTICS = [
    "AMIKACIN", "AMPI/AMOXCILLIN", "CEFUROXIME", "CEFEPIME",
    "CEFTAZIDIME", "CEFTRIAXONE", "CIPROFLOXACIN", "AMOX-CLAV ACID",
    "COTRIMOXAZOLE", "ERYTHROMYCIN", "GENTAMICIN", "IMIPENEM",
    "MEROPENEM", "LEVOFLOXACIN", "MINOCYCLINE", "PIP/TAZO",
    "TEICOPLANIN", "TIGECYCLINE", "VANCOMYCIN", "TOBRAMYCIN",
    "CLINDAMYCIN", "TETRACYCLINE", "PENICILLIN", "COLISTIN",
]

REQUIRED = [
    "Standard Nomenclature", "Gram Category", "AGE", "GENDER",
    "ACCESSION NUMBER", "CLINICAL  INFORMATION", *ANTIBIOTICS,
]


def parse_age_years(value):
    """Parse numeric/age-unit values into years without inventing values."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip().upper()
    if s in {"U", "NS", "<1", ""}:
        return np.nan
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return float(s)

    years = months = days = 0.0
    found = False
    patterns = [
        (r"(\d+(?:\.\d+)?)\s*(?:YEARS?|Y)\b", "years"),
        (r"(\d+(?:\.\d+)?)\s*(?:MONTHS?|M)\b", "months"),
        (r"(\d+(?:\.\d+)?)\s*(?:DAYS?|D)\b", "days"),
    ]
    for pattern, unit in patterns:
        for match in re.finditer(pattern, s):
            found = True
            x = float(match.group(1))
            if unit == "years":
                years += x
            elif unit == "months":
                months += x / 12
            else:
                days += x / 365
    return years + months + days if found else np.nan


def normalise_ast(series):
    return series.astype("string").str.strip().str.upper()


def canonical(value):
    if pd.isna(value):
        return "<NA>"
    return str(value).strip().casefold()


def make_exact_duplicate_group(df):
    """Create stable full-row duplicate groups without changing source values."""
    source_cols = list(df.columns)
    keys = df[source_cols].apply(
        lambda row: "|".join(canonical(v) for v in row), axis=1
    )
    duplicated = keys.duplicated(keep=False)
    group = pd.Series(pd.NA, index=df.index, dtype="object")
    mapping = {}
    next_id = 1
    for key in keys[duplicated].drop_duplicates():
        mapping[key] = f"EXACT_{next_id}"
        next_id += 1
    group.loc[duplicated] = keys.loc[duplicated].map(mapping)
    return group


def load_inputs():
    if not GRAM_FILE.exists():
        raise FileNotFoundError(f"Missing Gram-classified input: {GRAM_FILE.resolve()}")
    if not AUDIT_FILE.exists():
        raise FileNotFoundError(f"Missing AST audit input: {AUDIT_FILE.resolve()}")

    df = pd.read_excel(GRAM_FILE, sheet_name=GRAM_SHEET)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise KeyError("Missing required columns in Gram-classified data:\n" +
                       "\n".join(f" - {c}" for c in missing))

    audit = pd.read_excel(AUDIT_FILE, sheet_name="Eligibility_By_Gram")
    eligible = audit.loc[audit["Eligible for modelling"].eq(True)].copy()

    required_audit = {
        "Antibiotic", "Gram group", "N tested", "S", "NS (I+R)",
        "Minority class", "Eligible for modelling"
    }
    missing_audit = required_audit - set(audit.columns)
    if missing_audit:
        raise KeyError(f"Missing required columns in Eligibility_By_Gram: {sorted(missing_audit)}")

    # Only the authoritative per-Gram eligibility table may gate cohort creation.
    eligible = eligible.loc[eligible["Gram group"].isin(MODELLING_GRAM_GROUPS)].copy()
    if len(eligible) == 0:
        raise ValueError("No eligible antibiotic × Gram pairs were found.")

    return df, eligible


def build_repeat_mapping(audit_file):
    """Map accession numbers to the Phase 1–7 repeat-candidate group IDs."""
    rep = pd.read_excel(audit_file, sheet_name="Repeat_Isolate_Candidates")
    required = {"Repeat Candidate Group", "ACCESSION NUMBER"}
    if not required.issubset(rep.columns):
        raise KeyError("Repeat_Isolate_Candidates lacks required columns.")
    rep = rep[["Repeat Candidate Group", "ACCESSION NUMBER"]].dropna(subset=["ACCESSION NUMBER"])
    rep["ACCESSION KEY"] = pd.to_numeric(rep["ACCESSION NUMBER"], errors="coerce").astype("Int64").astype("string")

    conflicts = (
        rep.groupby("ACCESSION KEY")["Repeat Candidate Group"]
        .nunique()
        .loc[lambda s: s > 1]
    )
    if len(conflicts):
        raise ValueError(f"An accession maps to multiple repeat-candidate groups: {conflicts.index.tolist()}")

    return rep.drop_duplicates("ACCESSION KEY").set_index("ACCESSION KEY")["Repeat Candidate Group"].to_dict()


def make_cohorts(df, eligible, repeat_map):
    work = df.copy()

    # Exact duplicate groups computed on the untouched input, before any
    # synthetic per-row identifier is added (a unique ID would otherwise
    # make every row appear distinct and silently defeat this check).
    work["Exact_Duplicate_Group"] = make_exact_duplicate_group(df)

    work["Source Row ID"] = np.arange(1, len(work) + 1)
    work["Age_years"] = work["AGE"].apply(parse_age_years)
    work["Gender_model"] = work["GENDER"].astype("string").str.strip().str.upper()
    work.loc[work["Gender_model"].isin(["", "NAN", "NONE", "NA", "N/A"]), "Gender_model"] = pd.NA
    work["Gram Reaction"] = work["Gram Category"]

    if work["Gram Reaction"].isna().any():
        raise ValueError("Gram Reaction contains missing values.")
    unexpected = set(work["Gram Reaction"].dropna().unique()) - set(MODELLING_GRAM_GROUPS) - {"Fungi / Not applicable"}
    if unexpected:
        raise ValueError(f"Unexpected Gram categories: {sorted(unexpected)}")

    accession_key = pd.to_numeric(work["ACCESSION NUMBER"], errors="coerce").astype("Int64").astype("string")
    work["Repeat_Candidate_Group"] = accession_key.map(repeat_map).astype("Int64")

    # Split-group identifier: repeat candidate group takes precedence; otherwise
    # exact duplicate group; otherwise the row itself is its own group.
    work["Split_Group_ID"] = pd.Series(pd.NA, index=work.index, dtype="object")
    work.loc[work["Repeat_Candidate_Group"].notna(), "Split_Group_ID"] = (
        "REPEAT_" + work.loc[work["Repeat_Candidate_Group"].notna(), "Repeat_Candidate_Group"].astype(str)
    )
    exact_only = work["Split_Group_ID"].isna() & work["Exact_Duplicate_Group"].notna()
    work.loc[exact_only, "Split_Group_ID"] = work.loc[exact_only, "Exact_Duplicate_Group"]
    work.loc[work["Split_Group_ID"].isna(), "Split_Group_ID"] = (
        "ROW_" + work.loc[work["Split_Group_ID"].isna(), "Source Row ID"].astype(str)
    )

    cohort_rows = []
    scenario_a_rows = []
    scenario_b_rows = []

    for _, pair in eligible.iterrows():
        antibiotic = str(pair["Antibiotic"])
        gram = str(pair["Gram group"])
        mask = work["Gram Reaction"].eq(gram)
        ast = normalise_ast(work[antibiotic])
        valid = mask & ast.isin(VALID_AST)
        c = work.loc[valid].copy()
        c["Antibiotic"] = antibiotic
        c["Gram group"] = gram
        c["AST_original"] = work.loc[valid, antibiotic].astype("string")
        c["Outcome_NS"] = ast.loc[valid].isin(["I", "R"]).astype(int)
        c["Outcome_label"] = np.where(c["Outcome_NS"].eq(1), "NS", "S")
        c["Cohort_ID"] = antibiotic + "__" + gram

        # Required Scenario A / B fields.
        scenario_a = c[[
            "Source Row ID", "Cohort_ID", "Antibiotic", "Gram group",
            "Outcome_NS", "Outcome_label", "Age_years", "Gender_model",
            "Gram Reaction", "Standard Nomenclature", "Split_Group_ID",
            "Repeat_Candidate_Group", "Exact_Duplicate_Group",
            "ACCESSION NUMBER"
        ]].copy()
        scenario_b = scenario_a.drop(columns=["Standard Nomenclature"]).copy()

        cohort_rows.append(c[[
            "Source Row ID", "ACCESSION NUMBER", "Standard Nomenclature",
            "ORGANISM" if "ORGANISM" in c.columns else "Standard Nomenclature",
            "AGE", "Age_years", "GENDER", "Gender_model", "Gram Reaction",
            "Antibiotic", "Gram group", "AST_original", "Outcome_NS",
            "Outcome_label", "Cohort_ID", "Split_Group_ID",
            "Repeat_Candidate_Group", "Exact_Duplicate_Group"
        ]].rename(columns={"ORGANISM": "ORGANISM_raw"}))
        scenario_a_rows.append(scenario_a)
        scenario_b_rows.append(scenario_b)

    cohort_long = pd.concat(cohort_rows, ignore_index=True)
    scenario_a = pd.concat(scenario_a_rows, ignore_index=True)
    scenario_b = pd.concat(scenario_b_rows, ignore_index=True)

    return work, cohort_long, scenario_a, scenario_b


def make_index(cohort_long, eligible):
    rows = []
    for _, pair in eligible.iterrows():
        antibiotic = pair["Antibiotic"]
        gram = pair["Gram group"]
        mask = cohort_long["Antibiotic"].eq(antibiotic) & cohort_long["Gram group"].eq(gram)
        c = cohort_long.loc[mask]
        s = int(c["Outcome_NS"].eq(0).sum())
        ns = int(c["Outcome_NS"].eq(1).sum())
        n = len(c)
        rows.append({
            "Cohort_ID": f"{antibiotic}__{gram}",
            "Antibiotic": antibiotic,
            "Gram group": gram,
            "N tested": n,
            "S": s,
            "NS (I+R)": ns,
            "Minority class": min(s, ns),
            "Eligibility_from_Audit": True,
            "Source_audit_N tested": int(pair["N tested"]),
            "Source_audit_S": int(pair["S"]),
            "Source_audit_NS": int(pair["NS (I+R)"]),
            "Outcome_coding": "NS (I+R) = 1; S = 0",
            "Scenario_A": "Age + Gender + Gram Reaction + Standard Nomenclature",
            "Scenario_B": "Age + Gender + Gram Reaction; organism withheld",
            "Scenario_C": "Pending locked clinical-note keyword dictionary",
        })
    return pd.DataFrame(rows)


def validate(cohort_long, index, eligible):
    # No fungi in primary modelling cohorts.
    assert not cohort_long["Gram group"].eq("Fungi / Not applicable").any()

    # No invalid AST values can enter the target cohort.
    assert set(cohort_long["AST_original"].dropna().str.strip().str.upper().unique()) <= VALID_AST

    # Target coding is exact and missing AST is excluded.
    assert cohort_long["Outcome_NS"].isin([0, 1]).all()
    assert cohort_long["AST_original"].notna().all()

    # Cohort counts must reproduce the audit eligibility table exactly.
    check = index.merge(
        eligible[["Antibiotic", "Gram group", "N tested", "S", "NS (I+R)"]],
        on=["Antibiotic", "Gram group"], how="left", suffixes=("_cohort", "_audit")
    )
    for col in ["N tested", "S", "NS (I+R)"]:
        if not (check[f"{col}_cohort"] == check[f"{col}_audit"]).all():
            bad = check.loc[check[f"{col}_cohort"] != check[f"{col}_audit"]]
            raise AssertionError(f"Cohort count mismatch for {col}:\n{bad}")

    # Every row belongs to exactly one eligible cohort.
    assert cohort_long[["Antibiotic", "Gram group"]].drop_duplicates().merge(
        eligible[["Antibiotic", "Gram group"]], on=["Antibiotic", "Gram group"], how="left", indicator=True
    )["_merge"].eq("both").all()


def main():
    df, eligible = load_inputs()
    repeat_map = build_repeat_mapping(AUDIT_FILE)
    work, cohort_long, scenario_a, scenario_b = make_cohorts(df, eligible, repeat_map)
    index = make_index(cohort_long, eligible)
    validate(cohort_long, index, eligible)

    qa = pd.DataFrame({
        "Check": [
            "Source rows in Gram-classified dataset",
            "Authoritative eligible antibiotic × Gram pairs",
            "Primary modelling records (long format)",
            "Gram-negative modelling records",
            "Gram-positive modelling records",
            "Fungi records excluded from primary modelling",
            "Repeat-isolate candidate groups retained",
            "Exact duplicate groups retained",
            "Missing AST converted to NS",
            "Scenario C keyword dictionary locked",
            "Train/test split performed",
            "Model training performed",
        ],
        "Result": [
            len(work),
            len(eligible),
            len(cohort_long),
            int(cohort_long["Gram group"].eq("Gram-negative").sum()),
            int(cohort_long["Gram group"].eq("Gram-positive").sum()),
            int(work["Gram Reaction"].eq("Fungi / Not applicable").sum()),
            int(cohort_long["Repeat_Candidate_Group"].nunique(dropna=True)),
            int(cohort_long["Exact_Duplicate_Group"].nunique(dropna=True)),
            "NO",
            "NO — pending explicit keyword specification",
            "NO",
            "NO",
        ]
    })

    scenario_c_status = pd.DataFrame({
        "Item": [
            "Scenario C definition",
            "Clinical-note keyword dictionary",
            "Time-to-positivity",
            "Status"
        ],
        "Status / Decision": [
            "Scenario A predictors + clinical-note keyword flags; exploratory only",
            "Not specified in the frozen methodology; no dictionary introduced in this script",
            "Excluded from Scenario A because real-time availability was not established",
            "Scenario C is pending a locked, documented keyword dictionary before modelling"
        ]
    })

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        qa.to_excel(writer, sheet_name="Cohort_QA", index=False)
        index.to_excel(writer, sheet_name="Cohort_Index", index=False)
        cohort_long.to_excel(writer, sheet_name="Cohort_Long", index=False)
        scenario_a.to_excel(writer, sheet_name="Scenario_A", index=False)
        scenario_b.to_excel(writer, sheet_name="Scenario_B", index=False)
        scenario_c_status.to_excel(writer, sheet_name="Scenario_C_Status", index=False)
        eligible.to_excel(writer, sheet_name="Eligibility_Source", index=False)

    print(f"Modelling cohorts complete: {OUTPUT_FILE.resolve()}")
    print(f"Eligible antibiotic × Gram cohorts: {len(index)}")
    print(f"Long-format modelling records: {len(cohort_long)}")
    print(f"Repeat-isolate candidate groups retained: {cohort_long['Repeat_Candidate_Group'].nunique(dropna=True)}")
    print("Scenario A/B cohort construction complete; no models trained and no split performed.")


if __name__ == "__main__":
    main()
