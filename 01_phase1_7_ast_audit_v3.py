"""
BSI ML PROJECT
Reproducible data-quality, leakage, AST and modelling-eligibility audit.

1. Eligibility is authoritative PER MODELLING GRAM GROUP, not pooled.
   Pooled AST counts remain descriptive only.
2. Repeat-isolate screening is no longer based only on full-row equality.
   In addition to exact duplicate rows, the script flags candidate repeated
   isolates using organism + full AST panel + age + gender + clinical notes,
   excluding ACCESSION NUMBER from the comparison key.
   These candidates are flagged for review; they are NOT automatically
   declared biological repeats.

Important: Gram Reaction has ONE source of truth in this pipeline.
This audit does NOT classify organisms itself. It consumes the output of
02_gram_classification.py:

    BSI_Gram_Classified_FINAL.xlsx

That file is produced from the retained WHONET organism Gram lookup. This
prevents the audit and downstream modelling code from maintaining
independent Gram-classification logic.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd

INPUT_FILE = Path("BSI_Gram_Classified_FINAL.xlsx")
OUTPUT_FILE = Path("BSI_AST_Audit.xlsx")
SHEET_NAME = "Gram Classified Data"
VALID_AST = {"S", "I", "R"}
MODELLING_GRAM_GROUPS = ["Gram-negative", "Gram-positive"]

ANTIBIOTICS = [
    "AMIKACIN", "AMPI/AMOXCILLIN", "CEFUROXIME", "CEFEPIME",
    "CEFTAZIDIME", "CEFTRIAXONE", "CIPROFLOXACIN", "AMOX-CLAV ACID",
    "COTRIMOXAZOLE", "ERYTHROMYCIN", "GENTAMICIN", "IMIPENEM",
    "MEROPENEM", "LEVOFLOXACIN", "MINOCYCLINE", "PIP/TAZO",
    "TEICOPLANIN", "TIGECYCLINE", "VANCOMYCIN", "TOBRAMYCIN",
    "CLINDAMYCIN", "TETRACYCLINE", "PENICILLIN", "COLISTIN",
]


def parse_age_years(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip().upper()
    if s in {"U", "NS", "<1"}:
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
            if unit == "years": years += x
            elif unit == "months": months += x / 12
            else: days += x / 365
    return years + months + days if found else np.nan


def normalise_ast(series):
    return series.astype("string").str.strip().str.upper()


def _canonical_for_match(value):
    if pd.isna(value):
        return "<NA>"
    return str(value).strip().casefold()


def phase1_duplicate_audit(df):
    # 1) Exact duplicate rows: all columns included.
    exact_mask = df.duplicated(keep=False)
    exact = df.loc[exact_mask].copy()
    if len(exact):
        exact_key_cols = list(df.columns)
        exact["_dup_key"] = exact[exact_key_cols].apply(
            lambda row: "|".join(_canonical_for_match(v) for v in row), axis=1
        )
        exact_group_sizes = exact.groupby("_dup_key").size()
    else:
        exact_group_sizes = pd.Series(dtype="int64")

    # 2) Candidate repeat isolates: accession excluded by design.
    #    Comparison fields follow the user's specified review rule.
    candidate_cols = [
        "Standard Nomenclature", "ORGANISM", "AGE", "GENDER",
        *ANTIBIOTICS, "CLINICAL  INFORMATION"
    ]
    missing_candidate_cols = [c for c in candidate_cols if c not in df.columns]
    if missing_candidate_cols:
        raise KeyError(f"Missing repeat-isolate comparison columns: {missing_candidate_cols}")

    candidate = df.copy()
    # Normalize only for matching; original values remain untouched.
    for col in candidate_cols:
        candidate[f"__match_{col}"] = candidate[col].map(_canonical_for_match)

    match_cols = [f"__match_{c}" for c in candidate_cols]
    candidate["__repeat_candidate_key"] = candidate[match_cols].agg("|".join, axis=1)
    candidate_sizes = candidate.groupby("__repeat_candidate_key")["__repeat_candidate_key"].transform("size")
    candidate = candidate[candidate_sizes > 1].copy()

    # Only retain groups with >1 distinct accession where accession exists;
    # this makes the output a repeat-isolate CANDIDATE list rather than a
    # duplicate-row list.
    def distinct_accessions(g):
        vals = g["ACCESSION NUMBER"].dropna().astype(str).str.strip()
        return vals.nunique()

    if len(candidate):
        keep_keys = []
        for key, g in candidate.groupby("__repeat_candidate_key", sort=False):
            if distinct_accessions(g) > 1:
                keep_keys.append(key)
        candidate = candidate[candidate["__repeat_candidate_key"].isin(keep_keys)].copy()

    # Assign a stable review group ID.
    if len(candidate):
        key_to_id = {k: i + 1 for i, k in enumerate(candidate["__repeat_candidate_key"].drop_duplicates())}
        candidate["Repeat Candidate Group"] = candidate["__repeat_candidate_key"].map(key_to_id)
    else:
        candidate["Repeat Candidate Group"] = pd.Series(dtype="Int64")

    # Concise review output.
    review_cols = [
        "Repeat Candidate Group", "ACCESSION NUMBER", "ORGANISM",
        "Standard Nomenclature", "AGE", "GENDER", "CLINICAL  INFORMATION",
        *ANTIBIOTICS
    ]
    candidate_review = candidate[review_cols].sort_values(
        ["Repeat Candidate Group", "ACCESSION NUMBER"]
    ) if len(candidate) else pd.DataFrame(columns=review_cols)

    return exact_group_sizes, candidate_review


def phase1_audit(df):
    parsed_age = df["AGE"].apply(parse_age_years)
    exact_groups, repeat_candidates = phase1_duplicate_audit(df)
    results = pd.DataFrame({
        "Check": [
            "Analytical records", "Unique Standard Nomenclature values",
            "Missing Standard Nomenclature", "Missing accession number",
            "Unique non-missing accession numbers", "Exact duplicate row groups",
            "Rows in exact duplicate groups", "Repeat-isolate candidate groups",
            "Rows in repeat-isolate candidate groups", "Missing age",
            "Age values not parseable for QA", "Missing gender",
            "Missing clinical information", "Non-missing CULTURE POSITIVE",
        ],
        "Result": [
            len(df), df["Standard Nomenclature"].nunique(dropna=True),
            int(df["Standard Nomenclature"].isna().sum()),
            int(df["ACCESSION NUMBER"].isna().sum()),
            df["ACCESSION NUMBER"].nunique(dropna=True), len(exact_groups),
            int(exact_groups.sum()) if len(exact_groups) else 0,
            int(repeat_candidates["Repeat Candidate Group"].nunique()) if len(repeat_candidates) else 0,
            len(repeat_candidates), int(df["AGE"].isna().sum()),
            int(df["AGE"].notna().sum() - parsed_age.notna().sum()),
            int(df["GENDER"].isna().sum()), int(df["CLINICAL  INFORMATION"].isna().sum()),
            int(df["CULTURE POSITIVE"].notna().sum()),
        ],
    })
    return results, parsed_age, repeat_candidates


def leakage_audit(df):
    def availability_count(col):
        return int(df[col].notna().sum()) if col in df.columns else 0
    return pd.DataFrame({
        "Field / feature": ["Standard Nomenclature", "Gram Reaction", "Age", "Gender", "ESBL", "AMPC", "CRE", "CULTURE POSITIVE", "CLINICAL INFORMATION"],
        "Non-missing values": [availability_count(c) for c in ["Standard Nomenclature", "Gram Reaction", "AGE", "GENDER", "ESBL", "AMPC", "CRE", "CULTURE POSITIVE", "CLINICAL  INFORMATION"]],
        "Phase 3 decision": [
            "Primary Scenario A candidate", "Primary Scenario A candidate",
            "Primary Scenario A candidate after reproducible parsing", "Primary Scenario A candidate",
            "Exclude from primary predictors unless pre-prediction availability is documented",
            "Exclude from primary predictors unless pre-prediction availability is documented",
            "Exclude from primary predictors unless pre-prediction availability is documented",
            "Exclude from Scenario A unless real-time availability is documented",
            "Scenario C exploratory only unless pre-selection timestamp is documented",
        ],
    })


def ast_audit(df):
    rows, non_sir_rows = [], []
    for antibiotic in ANTIBIOTICS:
        values = normalise_ast(df[antibiotic])
        valid = values.isin(VALID_AST)
        n_tested = int(valid.sum())
        s, i, r = int((values == "S").sum()), int((values == "I").sum()), int((values == "R").sum())
        ns, minority = i + r, min(s, i + r)
        invalid_mask = values.notna() & ~values.isin(VALID_AST)
        invalid_count = int(invalid_mask.sum())
        unavailable_count = int(len(df) - n_tested - invalid_count)
        rows.append({
            "Antibiotic": antibiotic, "N tested": n_tested, "S": s, "I": i, "R": r,
            "NS (I+R)": ns, "%NS": round(100 * ns / n_tested, 1) if n_tested else np.nan,
            "Minority class": minority, "Non-S/I/R entries": invalid_count,
            "Missing / unavailable": unavailable_count,
            "Pooled eligible (descriptive only)": bool(n_tested >= 40 and minority >= 12),
        })
        if invalid_count:
            for value, count in values[invalid_mask].value_counts(dropna=False).items():
                non_sir_rows.append({"Antibiotic": antibiotic, "Non-S/I/R value": value, "Count": int(count)})
    return pd.DataFrame(rows), pd.DataFrame(non_sir_rows)


def eligibility_by_gram(df):
    rows = []
    for antibiotic in ANTIBIOTICS:
        values = normalise_ast(df[antibiotic])
        for gram in MODELLING_GRAM_GROUPS:
            mask = df["Gram Reaction"].eq(gram)
            valid = mask & values.isin(VALID_AST)
            n = int(valid.sum())
            s = int((valid & values.eq("S")).sum())
            ns = int((valid & values.isin({"I", "R"})).sum())
            minority = min(s, ns)
            rows.append({
                "Antibiotic": antibiotic,
                "Gram group": gram,
                "N tested": n,
                "S": s,
                "NS (I+R)": ns,
                "Minority class": minority,
                "Eligible for modelling": bool(n >= 40 and minority >= 12),
                "N>=40": bool(n >= 40),
                "Minority>=12": bool(minority >= 12),
            })
    return pd.DataFrame(rows)


def create_eda_tables(df):
    organism_frequency = (df.groupby(["Standard Nomenclature", "Gram Reaction"], dropna=False).size().reset_index(name="N").sort_values("N", ascending=False))
    rows = []
    for antibiotic in ANTIBIOTICS:
        values = normalise_ast(df[antibiotic])
        for group in ["Gram-negative", "Gram-positive", "Fungi / Not applicable"]:
            mask = df["Gram Reaction"].eq(group)
            s = int((mask & values.eq("S")).sum()); i = int((mask & values.eq("I")).sum()); r = int((mask & values.eq("R")).sum())
            rows.append({"Antibiotic": antibiotic, "Gram group": group, "N tested": s+i+r, "S": s, "I": i, "R": r, "NS (I+R)": i+r})
    return organism_frequency, pd.DataFrame(rows)


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE.resolve()}")
    df = pd.read_excel(INPUT_FILE, sheet_name=SHEET_NAME)
    required = ["Standard Nomenclature", "Gram Category", "Reference", "Review Status", "Manual Review",
                "AGE", "GENDER", "ACCESSION NUMBER", "CULTURE POSITIVE",
                "CLINICAL  INFORMATION", "ESBL", "AMPC", "CRE"] + ANTIBIOTICS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError("Required columns missing from Gram-classified input:\n" + "\n".join(f" - {x}" for x in missing))

    # Single source of truth: 02_gram_classification.py already joined the
    # retained organism->Gram lookup into this dataset.
    if df["Gram Category"].isna().any():
        raise ValueError("Gram Category contains missing values.")
    if df["Manual Review"].astype(str).str.casefold().eq("yes").any():
        raise ValueError("Gram-classified input still contains Manual Review=Yes records.")

    allowed_gram = {"Gram-negative", "Gram-positive", "Fungi / Not applicable"}
    observed_gram = set(df["Gram Category"].dropna().unique())
    unexpected_gram = observed_gram - allowed_gram
    if unexpected_gram:
        raise ValueError(f"Unexpected Gram categories: {sorted(unexpected_gram)}")

    df["Gram Reaction"] = df["Gram Category"]
    phase1, _, repeat_candidates = phase1_audit(df)
    gram_audit = df.groupby(["Standard Nomenclature", "Gram Reaction"], dropna=False).size().reset_index(name="N").sort_values(["Gram Reaction", "N"], ascending=[True, False])

    gram_source_audit = (
        df[["Standard Nomenclature", "Gram Reaction", "Reference", "Review Status", "Manual Review"]]
        .drop_duplicates()
        .sort_values(["Gram Reaction", "Standard Nomenclature"])
    )
    leakage = leakage_audit(df)
    ast, non_sir = ast_audit(df)
    eligibility = eligibility_by_gram(df)
    eligible = eligibility.loc[eligibility["Eligible for modelling"]].copy()
    organism_frequency, ast_by_gram = create_eda_tables(df)

    summary = pd.DataFrame({"Metric": [
        "Analytical records", "Gram-negative records", "Gram-positive records", "Fungi / Not applicable records",
        "Unique standardized organisms", "Pooled eligible antibiotics (descriptive only)",
        "Eligible antibiotic × Gram pairs (authoritative)", "Exact duplicate groups", "Repeat-isolate candidate groups",
        "Primary outcome coding"],
        "Result": [len(df), int((df["Gram Reaction"]=="Gram-negative").sum()), int((df["Gram Reaction"]=="Gram-positive").sum()), int((df["Gram Reaction"]=="Fungi / Not applicable").sum()),
                   df["Standard Nomenclature"].nunique(dropna=True), int(ast["Pooled eligible (descriptive only)"].sum()), int(eligibility["Eligible for modelling"].sum()),
                   int(phase1.loc[phase1["Check"]=="Exact duplicate row groups", "Result"].iloc[0]),
                   int(phase1.loc[phase1["Check"]=="Repeat-isolate candidate groups", "Result"].iloc[0]), "NS (I+R) = 1; S = 0"]})

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Executive Summary", index=False)
        phase1.to_excel(writer, sheet_name="Phase1_QA", index=False)
        gram_audit.to_excel(writer, sheet_name="Gram_Audit", index=False)
        gram_source_audit.to_excel(writer, sheet_name="Gram_Source_Audit", index=False)
        leakage.to_excel(writer, sheet_name="Phase2_3_Leakage", index=False)
        ast.to_excel(writer, sheet_name="AST_Audit", index=False)
        eligibility.to_excel(writer, sheet_name="Eligibility_By_Gram", index=False)
        non_sir.to_excel(writer, sheet_name="Non_SIR_Values", index=False)
        eligible.to_excel(writer, sheet_name="Eligible_Antibiotic_Gram_Pairs", index=False)
        organism_frequency.to_excel(writer, sheet_name="Organism_Frequency", index=False)
        ast_by_gram.to_excel(writer, sheet_name="AST_by_Gram", index=False)
        repeat_candidates.to_excel(writer, sheet_name="Repeat_Isolate_Candidates", index=False)

    print(f"Audit complete: {OUTPUT_FILE.resolve()}")
    print("Gram Reaction source = BSI_Gram_Classified_FINAL.xlsx (output of 02_gram_classification.py)")
    print("Authoritative eligibility = antibiotic × Gram group")
    print(f"Eligible antibiotic × Gram pairs: {len(eligible)}")
    print(f"Repeat-isolate candidate groups: {repeat_candidates['Repeat Candidate Group'].nunique() if len(repeat_candidates) else 0}")

if __name__ == "__main__":
    main()
