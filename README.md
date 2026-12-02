# Machine Learning-Based Prediction of Antibiotic Susceptibility in Bloodstream Infections

> **Research project:** A Machine Learning-Based Prediction of Appropriate Antibiotics in Bloodstream Infections After Positive Blood Culture Result in the Ghanaian Healthcare Setting.

This repository contains a reproducible machine-learning pipeline for predicting antimicrobial non-susceptibility among bacterial bloodstream infection (BSI) isolates. It evaluates whether routinely available patient and microbiological information can support earlier, data-informed assessment of antibiotic susceptibility after a positive blood culture result.

The project analyses antibiotic-specific cohorts separately within Gram-negative and Gram-positive bacterial groups. It compares three machine-learning models against non-learning clinical baselines and includes a downstream retrospective simulation of model-informed empirical antibiotic candidate selection and microbiological coverage.

**Important:** The work is a retrospective research analysis. It is not an autonomous prescribing system, does not establish clinical appropriateness for an individual patient, and should not be used to make treatment decisions.

---

## Table of contents

- [Background and motivation](#background-and-motivation)
- [Research aim](#research-aim)
- [Analytical approach](#analytical-approach)
- [Outcome definition](#outcome-definition)
- [Predictor scenarios](#predictor-scenarios)
- [Models and comparators](#models-and-comparators)
- [Validation and leakage prevention](#validation-and-leakage-prevention)
- [Threshold selection](#threshold-selection)
- [Evaluation metrics](#evaluation-metrics)
- [Repository structure](#repository-structure)
- [Pipeline execution order](#pipeline-execution-order)
- [Installation and requirements](#installation-and-requirements)
- [Input data and expected files](#input-data-and-expected-files)
- [Outputs](#outputs)
- [Clinical-utility simulation](#clinical-utility-simulation)
- [Methodological safeguards and limitations](#methodological-safeguards-and-limitations)
- [Reproducibility](#reproducibility)
- [Disclaimer](#disclaimer)

## Background and motivation

Bloodstream infections can progress rapidly and are associated with substantial morbidity and mortality, particularly when effective antimicrobial treatment is delayed. Following a positive blood culture, clinicians may need to initiate or adjust empirical antimicrobial therapy while awaiting organism identification and antimicrobial susceptibility testing (AST).

Antimicrobial resistance complicates this decision. The susceptibility profile of bacterial isolates can vary across healthcare settings and populations, making locally relevant evidence important. Machine learning may offer a way to identify patterns in routinely collected laboratory and patient data and estimate the likelihood that an isolate will be non-susceptible to particular antibiotics.

This project investigates that possibility using BSI data from the Ghanaian healthcare setting. It focuses on antibiotic-specific prediction, separate Gram-group modelling, rigorous validation, and comparison with established non-learning baselines.

## Research aim

To develop and evaluate machine-learning models for predicting antibiotic non-susceptibility in bloodstream infection isolates after a positive blood culture result, using available patient and microbiological characteristics in the Ghanaian healthcare setting.

The analytical work is designed to:

1. Prepare and audit the laboratory dataset for reliable analysis.
2. Construct eligible antibiotic-specific cohorts for Gram-negative and Gram-positive organisms.
3. Develop and compare Logistic Regression, Random Forest and XGBoost models.
4. Evaluate model performance against majority-class and local-antibiogram baselines.
5. Examine the effect of including or withholding organism identity.
6. Explore the potential clinical utility of predicted susceptibility through a retrospective candidate-selection and coverage simulation.

## Analytical approach

The pipeline is organised into sequential stages. Data preparation, cohort construction, modelling, threshold selection, evaluation and reporting are kept separate so that each stage has a defined input, output and methodological responsibility.

```text
Standardised BSI laboratory dataset
                 |
                 v
      Organism Gram classification
                 |
                 v
       AST and data-quality audit
                 |
                 v
    Antibiotic × Gram-group cohorts
                 |
                 v
       Locked group-aware split
                 |
                 v
     Preprocessing and imbalance audit
                 |
          +------+------+
          |             |
          v             v
    Clinical baselines  ML models
          |             |
          |       +-----+-----+
          |       |     |     |
          |       LR    RF   XGBoost
          |             |
          |       Hyperparameter tuning
          |             |
          |       Threshold selection
          +-------------+
                 |
                 v
       Final performance evaluation
                 |
                 v
       Results and visualisation
                 |
                 v
 Retrospective antibiotic coverage simulation
```

### 1. Data preparation and quality assurance

The pipeline expects a standardised analytical dataset containing organism nomenclature, demographic information and AST results. Organism classification is performed using an explicit WHONET-derived lookup file rather than heuristic classification.

The AST audit includes:

- Validation and normalisation of AST categories.
- Assessment of missing and unavailable AST results.
- Antibiotic eligibility assessment within each Gram group.
- Exact duplicate-row screening.
- Identification of candidate repeat isolates using organism, AST panel, age, gender and clinical information, excluding accession number from the comparison key.
- Review of modelling eligibility and data-quality issues.

Candidate repeat-isolate matches are flagged for review; they are not automatically treated as confirmed biological repeat isolates.

### 2. Organism classification and cohort construction

Organisms are assigned to one of three categories:

- Gram-positive
- Gram-negative
- Fungi / Not applicable

The primary bacterial modelling analysis uses Gram-positive and Gram-negative groups. Fungi / Not applicable are excluded from the primary bacterial modelling cohorts.

Cohorts are constructed separately for each eligible antibiotic and Gram group. Missing or unavailable AST results are excluded from the relevant antibiotic-specific cohort; they are not interpreted as resistance.

### 3. Predictor scenarios

Two predictor scenarios are implemented:

| Scenario | Predictors | Analytical purpose |
|---|---|---|
| **Scenario A** | Age, gender, Gram reaction and standard organism nomenclature | Organism-informed primary analysis |
| **Scenario B** | Age, gender and Gram reaction | Organism-withheld analysis to examine prediction without organism identity |

Time-to-positivity is excluded because its availability at the intended prediction point was not established. A clinical-note keyword scenario is not implemented because an approved, locked keyword specification was not available in the supplied pipeline.

## Outcome definition

The prediction target is binary antimicrobial non-susceptibility:

| Original AST result | Model outcome | Interpretation |
|---|---:|---|
| Susceptible (S) | `0` | Susceptible |
| Intermediate (I) | `1` | Non-susceptible |
| Resistant (R) | `1` | Non-susceptible |

Thus:

- **Positive class (`1`):** Non-susceptible (NS), combining intermediate and resistant results.
- **Negative class (`0`):** Susceptible (S).

This binary definition is applied consistently across the antibiotic-specific modelling cohorts.

## Models and comparators

### Machine-learning models

Three models are implemented:

1. **Logistic Regression (LR):** A linear classification model used as an interpretable reference model.
2. **Random Forest (RF):** An ensemble of decision trees capable of modelling non-linear relationships and feature interactions.
3. **XGBoost:** A gradient-boosted tree ensemble used to model potentially complex patterns in the predictors.

Each model is trained separately for eligible antibiotic × Gram-group cohorts and both predictor scenarios.

### Non-learning clinical baselines

The machine-learning models are compared with:

- **Majority-class baseline:** Predicts the majority outcome in the training data.
- **Local-antibiogram baseline:** Uses training-data susceptibility information to estimate non-susceptibility. Organism-specific rates are used only when at least 30 training isolates are available for that organism; otherwise, the antibiotic-specific Gram-group rate is used.

The baselines are evaluated using the same primary evaluation framework as the machine-learning models.

## Validation and leakage prevention

The project incorporates safeguards intended to reduce data leakage and overly optimistic performance estimates.

### Locked, group-aware train/test splitting

- Splitting is performed separately within each antibiotic × Gram-group cohort.
- The target is NS = 1 and S = 0.
- Exact duplicate groups and candidate repeat-isolate groups are kept together.
- A `Split_Group_ID` cannot be divided between training and test sets.
- The split aims for an approximately 15–20% test set while preserving class balance.
- The split is deterministic.

The locked split is generated once and consumed by downstream modelling stages; model scripts do not regenerate it.

### Training-fold-only preprocessing

Preprocessing is fitted within the training data or cross-validation training folds:

- Numeric age values: median imputation.
- Numeric scaling: StandardScaler, where applicable (particularly for Logistic Regression).
- Categorical predictors: most-frequent imputation and one-hot encoding.
- Unknown categorical levels are handled by the encoder.

The primary imbalance strategy is class weighting (`class_weight='balanced'` where supported, or `scale_pos_weight` for XGBoost). SMOTE is reserved for sensitivity analysis and is not used in the primary modelling workflow.

### Group-aware cross-validation

`StratifiedGroupKFold` is used to preserve group integrity during cross-validation while seeking to maintain class balance. The default is five folds, with fold counts reduced when training minority-class support is limited. Cohorts with fewer than three training minority observations are not eligible for CV-based tuning under the implemented rules.

For cohorts with fewer than 10 minority-class observations in the locked test set, pooled out-of-fold (OOF) evaluation is used as the primary reporting framework. For cohorts meeting the threshold, the locked test set is primary.

## Hyperparameter tuning

Hyperparameter tuning is performed using training data only. The locked test observations are not used to select model parameters.

The implemented search spaces are deliberately compact:

| Model | Tuned parameters |
|---|---|
| Logistic Regression | `C`: 0.1, 1.0, 10.0 |
| Random Forest | Number of trees, maximum depth, minimum samples per leaf and maximum features |
| XGBoost | Number of estimators, maximum depth and learning rate, with other specified settings held fixed |

The primary selection criterion is the highest mean cross-validation AUROC. Mean PR-AUC is used as the tie-breaker. The final clinical threshold is selected in a separate stage.

## Threshold selection

The threshold-selection stage rebuilds the tuned models and generates group-aware out-of-fold probabilities using training data.

The implemented primary threshold rule is:

- Candidate thresholds from 0.01 to 0.99.
- Degenerate thresholds that predict only one class are excluded.
- A minimum susceptible-isolate specificity of 0.50 is required for the primary rule.
- The primary objective is to maximise sensitivity for non-susceptibility, prioritising the reduction of false-susceptible predictions.
- Ties are resolved by maximising specificity, then F1, and finally choosing the threshold closest to 0.50.
- If no candidate meets the specificity floor, a pre-specified Youden's J fallback is used and flagged.

Specificity floors of 0.33 and 0.67 are evaluated as pre-specified sensitivity analyses.

**Methodological note:** The 0.50 specificity floor and the explicit tie-breaking procedure are implementation decisions documented in the threshold-selection code. They should be retained in the methods documentation when reporting the analysis.

## Evaluation metrics

The final evaluation includes discrimination, classification, calibration and clinically relevant error measures.

| Metric | Purpose |
|---|---|
| AUROC | Discrimination between susceptible and non-susceptible isolates |
| PR-AUC | Precision-recall performance, particularly relevant to class imbalance |
| Sensitivity for NS | Ability to identify non-susceptible isolates |
| Specificity for S | Ability to correctly identify susceptible isolates |
| Precision / Positive predictive value | Proportion of predicted non-susceptible results that are truly non-susceptible |
| Negative predictive value | Proportion of predicted susceptible results that are truly susceptible |
| F1 score | Harmonic mean of precision and recall |
| Accuracy | Overall proportion of correct classifications |
| Brier score | Probability prediction error; lower values indicate better probabilistic accuracy |
| False-susceptible errors | Non-susceptible isolates incorrectly classified as susceptible |
| False-resistant errors | Susceptible isolates incorrectly classified as non-susceptible |

The evaluation also includes group-aware bootstrap uncertainty intervals and paired model-versus-baseline comparisons where implemented in the final evaluation stage.

For pooled OOF evaluation, held-out predictions are combined according to the pipeline's evaluation rules. Fold-aware AUROC and PR-AUC summaries are calculated as implemented in the evaluation script.

## Repository structure

The following is the recommended repository layout for the supplied project files. The numbered filenames below use clean repository names; remove upload-specific suffixes such as `(1)` when organising the files.

```text
.
├── README.md
│
├── scripts/
│   ├── 01_phase1_7_ast_audit_v3.py
│   ├── 02_gram_classification.py
│   ├── 03_build_modelling_cohorts.py
│   ├── 04_locked_train_test_split.py
│   ├── 05_preprocessing_imbalance.py
│   ├── 06_nonlearned_baselines.py
│   ├── 07_logistic_regression.py
│   ├── 08_random_forest.py
│   ├── 09_xgboost.py
│   ├── 10_hyperparameter_tuning.py
│   ├── 11_threshold_selection.py
│   └── 12_final_performance_evaluation.py
│
├── notebooks/
│   ├── 13_results_analysis_and_visualization_FINAL_v8.ipynb
│   └── 14_retrospective_empirical_antibiotic_selection_simulation_v2_executed.ipynb
│
├── data/
│   ├── PROJECT_BLOOD_Standardized_Organisms_FINAL_v2.xlsx
│   └── WHONET_organism_gram_lookup.csv
│
├── outputs/
│   ├── intermediate/
│   ├── results_output/
│   └── clinical_utility_output/
│
└── requirements.txt
```

The `data/` and `outputs/` entries illustrate the expected organisation; the supplied code expects several input and intermediate workbooks in its working directory unless their paths are changed. The raw dataset, lookup file, generated workbooks and `requirements.txt` were not among the supplied project files. Do not assume they are included in this repository.

## Pipeline execution order

Run the stages in dependency order. The supplied filenames begin at `01` and continue through `14`, while the scripts' internal documentation refers to analytical phases (including Phases 9–15); the two numbering systems are not identical.

| Order | Script / notebook | Main purpose | Main output |
|---:|---|---|---|
| 1 | `02_gram_classification.py` | Apply the reviewed WHONET organism-to-Gram lookup | `BSI_Gram_Classified_FINAL.xlsx` |
| 2 | `01_phase1_7_ast_audit_v3.py` | AST, data-quality, duplicate and eligibility audit | `BSI_AST_Audit.xlsx` |
| 3 | `03_build_modelling_cohorts.py` | Build antibiotic × Gram-group modelling cohorts | `BSI_Modelling_Cohorts.xlsx` |
| 4 | `04_locked_train_test_split.py` | Generate locked, group-aware train/test assignments | `BSI_Locked_Splits.xlsx` |
| 5 | `05_preprocessing_imbalance.py` | Document preprocessing and class-imbalance decisions | `BSI_Preprocessing_Imbalance.xlsx` |
| 6 | `06_nonlearned_baselines.py` | Generate majority-class and local-antibiogram baselines | `BSI_Baselines.xlsx` |
| 7 | `07_logistic_regression.py` | Fit Logistic Regression models | `BSI_Logistic_Regression.xlsx` |
| 8 | `08_random_forest.py` | Fit Random Forest models | `BSI_Random_Forest.xlsx` |
| 9 | `09_xgboost.py` | Fit XGBoost models | `BSI_XGBoost.xlsx` |
| 10 | `10_hyperparameter_tuning.py` | Tune model hyperparameters using training-only CV | `BSI_Hyperparameter_Tuning.xlsx` |
| 11 | `11_threshold_selection.py` | Select thresholds and generate prediction-level outputs | `BSI_Threshold_Selection.xlsx` |
| 12 | `12_final_performance_evaluation.py` | Produce primary and sensitivity-analysis evaluations | `BSI_Final_Performance_Evaluation.xlsx` |
| 13 | `13_results_analysis_and_visualization_FINAL_v8.ipynb` | Generate thesis-ready tables, figures and narrative | `results_output/` |
| 14 | `14_retrospective_empirical_antibiotic_selection_simulation_v2_executed.ipynb` | Simulate model-informed candidate sets and retrospective coverage | `clinical_utility_output/` |

**Upstream prerequisite:** The standardised analytical workbook and the WHONET lookup must be prepared and reviewed before running the supplied scripts. The standardisation process itself is not included in the uploaded files. The AST audit consumes the Gram-classified workbook produced by the Gram-classification script, so run the Gram-classification stage before the audit.

The modelling scripts and notebooks read and write Excel workbooks using the filenames shown in their source. Place the required input workbooks in the expected working directory or update the path constants before execution.

### Running Python scripts

From the project root, run the scripts in sequence, for example:

```bash
python scripts/02_gram_classification.py
python scripts/01_phase1_7_ast_audit_v3.py
python scripts/03_build_modelling_cohorts.py
python scripts/04_locked_train_test_split.py
python scripts/05_preprocessing_imbalance.py
python scripts/06_nonlearned_baselines.py
python scripts/07_logistic_regression.py
python scripts/08_random_forest.py
python scripts/09_xgboost.py
python scripts/10_hyperparameter_tuning.py
python scripts/11_threshold_selection.py
python scripts/12_final_performance_evaluation.py
```

Then open and execute the two notebooks in order, after their required upstream workbooks have been generated.

## Installation and requirements

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install the main dependencies:

```bash
pip install numpy pandas scikit-learn xgboost openpyxl matplotlib seaborn jupyter
```

The supplied scripts and notebooks use:

- Python
- NumPy
- pandas
- scikit-learn
- XGBoost
- openpyxl
- Matplotlib
- Seaborn
- Jupyter Notebook

No pinned dependency versions were provided with the supplied files. For reproducible execution, record the tested Python and package versions in a `requirements.txt` or environment file after confirming a successful run.

## Input data and expected files

The pipeline expects the following key inputs at different stages:

| Input | Role |
|---|---|
| `PROJECT_BLOOD_Standardized_Organisms_FINAL_v2.xlsx` | Standardised analytical BSI dataset used for Gram classification |
| `WHONET_organism_gram_lookup.csv` | Reviewed organism classification lookup, including category, reference and review status |
| `BSI_Gram_Classified_FINAL.xlsx` | Classified dataset consumed by the AST audit and cohort builder |
| `BSI_AST_Audit.xlsx` | AST quality and antibiotic eligibility audit |
| `BSI_Modelling_Cohorts.xlsx` | Long-format antibiotic-specific modelling cohorts |
| `BSI_Locked_Splits.xlsx` | Locked train/test assignments |
| `BSI_Preprocessing_Imbalance.xlsx` | Preprocessing and class-imbalance summary |
| `BSI_Baselines.xlsx` | Non-learning baseline predictions and evaluation data |
| `BSI_Hyperparameter_Tuning.xlsx` | Training-only model tuning results |
| `BSI_Threshold_Selection.xlsx` | Selected thresholds and isolate-level prediction outputs |
| `BSI_Final_Performance_Evaluation.xlsx` | Final primary and sensitivity-analysis results |

The first two files are upstream inputs; the remaining workbooks are generated by the pipeline. Keep the exact column names and worksheet names expected by each script.

## Outputs

### Final performance evaluation

`BSI_Final_Performance_Evaluation.xlsx` contains the final evaluation outputs, including primary performance, model-versus-baseline comparisons, sensitivity analyses, prediction QA and uncertainty intervals.

### Results analysis and visualisation — Phase 16

The results notebook reads the Phase 15 final evaluation workbook. It is a read-only reporting layer: it does not retrain models, change thresholds or modify the upstream modelling results.

It generates:

- `results_output/tables/Thesis_Tables.xlsx` — consolidated thesis tables.
- `results_output/tables/*.csv` — individual table exports.
- `results_output/figures/*.png` — publication-resolution figures.
- `results_output/results_narrative.txt` — automatically generated numerical results narrative.

The notebook includes cohort descriptions, primary model performance, Scenario A versus Scenario B comparisons, ML-versus-baseline comparisons, organism/antibiotic patterns, threshold sensitivity, calibration summaries and uncertainty visualisations. It validates expected row counts and prediction QA before proceeding.

### Retrospective selection and coverage simulation — Phase 17

The clinical-utility notebook reads the Phase 14 `Threshold_Predictions` and `Selected_Thresholds` outputs, and optionally the baseline workbook. It generates files under `clinical_utility_output/`, including tables and figures for:

- Isolate-level predicted-susceptible antibiotic candidate sets.
- Candidate-set size and retrospective coverage.
- Top-ranked model-informed candidate simulation.
- Antibiotic-level results by Gram group.
- Local-antibiogram comparisons where valid isolate-level baseline predictions are available.
- QA checks and summary visualisations.

## Clinical-utility simulation

The downstream simulation explores how locked susceptibility predictions might be translated into a set of candidate antibiotics for retrospective assessment.

Because the modelling target is non-susceptibility:

\[
P(S) = 1 - P(NS)
\]

For each isolate, antibiotic, model and scenario, the notebook:

1. Converts predicted non-susceptibility probability into predicted susceptibility probability.
2. Uses the threshold already selected in Phase 14; it does not select a new threshold.
3. Retains antibiotics classified as predicted susceptible as candidate agents.
4. Checks whether at least one candidate was confirmed susceptible by the eventual AST.
5. Optionally ranks candidates by predicted susceptibility probability, with deterministic tie-breaking by antibiotic name.

Reported measures include candidate-set coverage, selection coverage, selection false-susceptible rate and no-candidate rate.

The top-ranked candidate is a **model-informed ranking simulation**, not an antibiotic prescription or a claim of clinical appropriateness. The dataset does not provide all information required for treatment selection, such as allergies, renal function, drug interactions, infection source, severity, contraindications, local treatment guidelines and antimicrobial stewardship restrictions.

## Methodological safeguards and limitations

The project incorporates several safeguards, but its findings should be interpreted in light of the following:

- **Retrospective data:** The analysis uses historical laboratory data and does not constitute prospective clinical validation.
- **Local context:** Findings reflect the source dataset and should not automatically be generalised to other hospitals or populations.
- **Antibiotic-specific cohorts:** Not every isolate has an AST result for every antibiotic. Cohort comparisons must account for the different isolates and sample sizes represented.
- **Class imbalance and small cohorts:** Some antibiotic × Gram-group cohorts have limited minority-class observations. The pipeline uses a predefined OOF fallback for small test minorities and reports uncertainty.
- **Prediction-time availability:** Only features with an established availability rationale are included. Time-to-positivity is excluded in the supplied implementation.
- **Organism identity:** Scenario B withholds organism identity; it is an analytical comparison, not a separate clinical workflow.
- **Threshold rule:** The primary specificity floor and tie-breaking rule are explicit implementation decisions and should be reported transparently.
- **Clinical appropriateness:** Microbiological susceptibility alone does not establish that an antibiotic is appropriate for a patient.
- **Deployment:** The work does not establish real-time integration, prospective effectiveness, clinical safety or deployment readiness.

## Reproducibility

For a reproducible run:

1. Retain the source dataset and reviewed organism lookup used for the analysis.
2. Preserve the exact input workbook versions and expected worksheet/column names.
3. Run the scripts in the documented order.
4. Do not regenerate or modify the locked train/test split during downstream modelling.
5. Keep the training-only tuning and threshold-selection rules unchanged when reproducing the reported analysis.
6. Retain generated intermediate workbooks so each stage can be audited.
7. Record Python/package versions, execution dates and any changes to source data or configuration.
8. Re-run downstream stages when an upstream input or method changes; do not manually edit final results to make them agree.

Random seeds and key modelling settings are defined in the scripts. Reproducibility also depends on retaining the same source data, dependency versions and execution environment.

## Disclaimer

This repository is intended for academic and research purposes. Model outputs and retrospective coverage estimates are not medical advice and must not be used as a substitute for microbiological confirmation, clinical assessment, institutional treatment guidelines or qualified healthcare-professional judgement.

The project investigates the potential of machine learning to support antimicrobial susceptibility assessment after a positive blood culture. It does not independently determine the clinically appropriate antibiotic for a patient.
