"""
02_gram_classification.py

Purpose
-------
Apply the frozen, auditable organism -> Gram/fungal classification to the
standardized BSI analytical dataset.

Important methodological rule
-----------------------------
This script requires the explicit reference lookup file:

    WHONET_organism_gram_lookup.csv

The lookup records the Standard Nomenclature, assigned category, source,
and review status. Any organism in the analytical dataset missing from the
lookup causes the script to stop rather than silently guessing.

Primary source:
WHONET, WHO Collaborating Centre for Surveillance of Antimicrobial Resistance.
"""

from pathlib import Path
import pandas as pd

DATA_FILE = Path("PROJECT_BLOOD_Standardized_Organisms_FINAL_v2.xlsx")
LOOKUP_FILE = Path("WHONET_organism_gram_lookup.csv")

OUTPUT_FILE = Path("BSI_Gram_Classified_FINAL.xlsx")


def normalize(x):
    if pd.isna(x):
        return ""
    return str(x).strip().casefold()


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Missing input dataset: {DATA_FILE}")

    if not LOOKUP_FILE.exists():
        raise FileNotFoundError(
            f"Missing required Gram reference lookup: {LOOKUP_FILE}\n"
            "Do not proceed with heuristic Gram classification."
        )

    df = pd.read_excel(DATA_FILE, sheet_name="Standardized Data")
    lookup = pd.read_csv(LOOKUP_FILE)

    required_data = {"Standard Nomenclature"}
    required_lookup = {
        "Standard Nomenclature",
        "Gram Category",
        "Reference",
        "Review Status",
        "Manual Review",
    }

    if not required_data.issubset(df.columns):
        raise ValueError("Standardized Data is missing Standard Nomenclature.")

    if not required_lookup.issubset(lookup.columns):
        raise ValueError(
            f"Lookup is missing required columns: "
            f"{sorted(required_lookup - set(lookup.columns))}"
        )

    lookup["_key"] = lookup["Standard Nomenclature"].map(normalize)

    if lookup["_key"].duplicated().any():
        dupes = lookup.loc[lookup["_key"].duplicated(keep=False),
                           "Standard Nomenclature"].tolist()
        raise ValueError(f"Duplicate lookup keys detected: {dupes}")

    allowed = {"Gram-positive", "Gram-negative", "Fungi / Not applicable"}
    bad_categories = set(lookup["Gram Category"].dropna()) - allowed
    if bad_categories:
        raise ValueError(f"Unexpected Gram categories: {bad_categories}")

    df["_key"] = df["Standard Nomenclature"].map(normalize)

    mapped = df.merge(
        lookup[
            [
                "_key",
                "Gram Category",
                "Reference",
                "Review Status",
                "Manual Review",
            ]
        ],
        on="_key",
        how="left",
        validate="many_to_one",
    )

    missing = mapped["Gram Category"].isna()
    if missing.any():
        missing_orgs = sorted(
            mapped.loc[missing, "Standard Nomenclature"]
            .dropna()
            .astype(str)
            .unique()
        )
        raise ValueError(
            "Unmapped organisms detected. Manual/reference review is required:\n"
            + "\n".join(missing_orgs)
        )

    if (mapped["Manual Review"].astype(str).str.casefold() == "yes").any():
        review_orgs = sorted(
            mapped.loc[
                mapped["Manual Review"].astype(str).str.casefold() == "yes",
                "Standard Nomenclature",
            ].dropna().unique()
        )
        raise ValueError(
            "Manual-review organisms remain in the mapping: "
            + ", ".join(review_orgs)
        )

    mapped.drop(columns=["_key"], inplace=True)

    audit = (
        mapped.groupby(
            [
                "Standard Nomenclature",
                "Gram Category",
                "Reference",
                "Review Status",
                "Manual Review",
            ],
            dropna=False,
        )
        .size()
        .reset_index(name="N_records")
        .sort_values(["Gram Category", "Standard Nomenclature"])
    )

    summary = (
        mapped["Gram Category"]
        .value_counts(dropna=False)
        .rename_axis("Gram Category")
        .reset_index(name="N_records")
    )

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        mapped.to_excel(writer, sheet_name="Gram Classified Data", index=False)
        audit.to_excel(writer, sheet_name="Gram Mapping Audit", index=False)
        summary.to_excel(writer, sheet_name="Gram Summary", index=False)

    print(f"Created: {OUTPUT_FILE}")
    print("\nGram summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
