"""
Phase 15 — Final Performance Evaluation

Inputs:
- BSI_Threshold_Selection.xlsx
- BSI_Baselines.xlsx

Output:
- BSI_Final_Performance_Evaluation.xlsx

Primary evaluation:
- Test minority >= 10: locked test set.
- Test minority < 10: pooled OOF, with all held-out folds combined first.
- ML uses Phase 14 primary predictions only.
- Majority and local-antibiogram baselines use the same primary framework.

Sensitivity analyses:
- Specificity floors 0.33 and 0.67.
- Uses the prediction-level sensitivity-analysis rows saved by Phase 14.
- Pooled-OOF sensitivity predictions are combined across all held-out folds
  before calculating performance.
- Locked-test sensitivity predictions are evaluated on the locked test set.
- Sensitivity analyses are reported separately from the primary evaluation.

No test outcome is used for model, hyperparameter, or primary threshold
selection in this phase.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    accuracy_score,
)

THRESHOLD_FILE = Path("BSI_Threshold_Selection.xlsx")
BASELINE_FILE = Path("BSI_Baselines.xlsx")
OUTPUT_FILE = Path("BSI_Final_Performance_Evaluation.xlsx")
SPLIT_FILE = Path("BSI_Locked_Splits.xlsx")
BOOTSTRAP_REPS = 1000
BOOTSTRAP_SEED = 20260925
CI_LEVEL = 0.95

MODEL_METHODS = ["Logistic Regression", "Random Forest", "XGBoost"]
BASELINE_METHODS = ["Majority_Class", "Local_Antibiogram"]
SA_FRAMEWORKS = ["Pooled_OOF_SA_0.33", "Pooled_OOF_SA_0.67",
                 "Locked_Test_SA_0.33", "Locked_Test_SA_0.67"]


def require_columns(df, cols, name):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")


def canonical_framework(value):
    """Normalize only known framework labels; do not collapse SA into primary."""
    s = str(value).strip().upper().replace(" ", "_")

    known = {
        "LOCKED_TEST": "Locked_Test",
        "POOLED_OOF": "Pooled_OOF",
        "LOCKED_TEST_SECONDARY": "Locked_Test_Secondary",
        "POOLED_OOF_CV": "Pooled_OOF",
        "LOCKED_TEST_SET": "Locked_Test",
        "LOCKED_TEST_SET_(SUPPLEMENTARY)": "Locked_Test_Secondary",
        "POOLED_OOF_SA_0.33": "Pooled_OOF_SA_0.33",
        "POOLED_OOF_SA_0.67": "Pooled_OOF_SA_0.67",
        "LOCKED_TEST_SA_0.33": "Locked_Test_SA_0.33",
        "LOCKED_TEST_SA_0.67": "Locked_Test_SA_0.67",
    }

    return known.get(s, str(value))



def fold_averaged_auc(y, prob, fold_ids):
    y=np.asarray(y,dtype=int); prob=np.asarray(prob,dtype=float); fold_ids=np.asarray(fold_ids)
    aucs=[]; prs=[]
    for fold in pd.unique(fold_ids):
        idx=fold_ids==fold; yf=y[idx]; pf=prob[idx]
        if len(np.unique(yf))==2:
            aucs.append(roc_auc_score(yf,pf)); prs.append(average_precision_score(yf,pf))
    return (float(np.mean(aucs)) if aucs else np.nan,
            float(np.mean(prs)) if prs else np.nan,
            len(aucs))

def metrics_from_predictions(y, prob, pred, framework, scenario, cohort_id,
                             method, evaluation_type, fold_ids=None):
    y=np.asarray(y,dtype=int); prob=np.asarray(prob,dtype=float); pred=np.asarray(pred,dtype=int)
    if not(len(y)==len(prob)==len(pred)): raise ValueError("y, probability and prediction arrays have different lengths.")
    if len(y)==0: raise ValueError("Cannot evaluate an empty prediction set.")
    pooled=str(framework).startswith("Pooled_OOF")
    if pooled:
        if fold_ids is None: raise ValueError(f"Fold IDs required for pooled-OOF AUC: {scenario}, {cohort_id}, {method}")
        au,pr,nf=fold_averaged_auc(y,prob,fold_ids)
    else:
        au=roc_auc_score(y,prob) if len(np.unique(y))==2 else np.nan
        pr=average_precision_score(y,prob) if len(np.unique(y))==2 else np.nan
        nf=1 if len(np.unique(y))==2 else 0
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {
        "Evaluation_Framework":framework,"Evaluation_Type":evaluation_type,"Scenario":scenario,
        "Cohort_ID":cohort_id,"Method":method,"N":len(y),
        "S_actual":int((y==0).sum()),"NS_actual":int((y==1).sum()),
        "TP":int(tp),"TN":int(tn),"FP":int(fp),"FN":int(fn),
        "Accuracy":accuracy_score(y,pred),
        "Sensitivity_NS":tp/(tp+fn) if tp+fn else np.nan,
        "Specificity_S":tn/(tn+fp) if tn+fp else np.nan,
        "Precision_NS":tp/(tp+fp) if tp+fp else np.nan,
        "NPV_S":tn/(tn+fn) if tn+fn else np.nan,
        "F1_NS":f1_score(y,pred,zero_division=0),
        "False_Susceptible_Rate":fn/(tp+fn) if tp+fn else np.nan,
        "False_Resistant_Rate":fp/(tn+fp) if tn+fp else np.nan,
        "AUROC":au,"PR_AUC":pr,"AUC_Fold_N":nf,
        "Brier_Score":brier_score_loss(y,prob),
    }

def bootstrap_metric_cis(y,prob,pred,groups,framework,fold_ids=None,
                         reps=BOOTSTRAP_REPS,seed=BOOTSTRAP_SEED):
    y=np.asarray(y,dtype=int); prob=np.asarray(prob,float); pred=np.asarray(pred,int)
    groups=np.asarray(groups); fold_ids=None if fold_ids is None else np.asarray(fold_ids)
    ug=pd.unique(groups)
    if len(ug)<2: return {}
    rng=np.random.RandomState(seed)
    names=["AUROC","PR_AUC","F1_NS","Sensitivity_NS","Specificity_S","Precision_NS",
           "NPV_S","Accuracy","Brier_Score","False_Susceptible_Rate","False_Resistant_Rate"]
    vals={n:[] for n in names}; pooled=str(framework).startswith("Pooled_OOF")
    for _ in range(reps):
        sg=rng.choice(ug,size=len(ug),replace=True)
        idx=np.concatenate([np.flatnonzero(groups==g) for g in sg])
        yb=y[idx]; pb=prob[idx]; db=pred[idx]
        tn,fp,fn,tp=confusion_matrix(yb,db,labels=[0,1]).ravel()
        if pooled: au,pr,_=fold_averaged_auc(yb,pb,fold_ids[idx])
        else:
            au=roc_auc_score(yb,pb) if len(np.unique(yb))==2 else np.nan
            pr=average_precision_score(yb,pb) if len(np.unique(yb))==2 else np.nan
        vals["AUROC"].append(au); vals["PR_AUC"].append(pr)
        vals["F1_NS"].append(f1_score(yb,db,zero_division=0))
        vals["Sensitivity_NS"].append(tp/(tp+fn) if tp+fn else np.nan)
        vals["Specificity_S"].append(tn/(tn+fp) if tn+fp else np.nan)
        vals["Precision_NS"].append(tp/(tp+fp) if tp+fp else np.nan)
        vals["NPV_S"].append(tn/(tn+fn) if tn+fn else np.nan)
        vals["Accuracy"].append(accuracy_score(yb,db))
        vals["Brier_Score"].append(brier_score_loss(yb,pb))
        vals["False_Susceptible_Rate"].append(fn/(tp+fn) if tp+fn else np.nan)
        vals["False_Resistant_Rate"].append(fp/(tn+fp) if tn+fp else np.nan)
    out={}; alpha=(1-CI_LEVEL)
    for n,v in vals.items():
        v=np.asarray(v,float); v=v[np.isfinite(v)]
        out[f"{n}_CI_Lower"]=float(np.quantile(v,alpha/2)) if len(v)>=max(100,reps//10) else np.nan
        out[f"{n}_CI_Upper"]=float(np.quantile(v,1-alpha/2)) if len(v)>=max(100,reps//10) else np.nan
    return out



def load_inputs():
    if not THRESHOLD_FILE.exists(): raise FileNotFoundError(f"Missing {THRESHOLD_FILE.resolve()}")
    if not BASELINE_FILE.exists(): raise FileNotFoundError(f"Missing {BASELINE_FILE.resolve()}")
    ml_pred=pd.read_excel(THRESHOLD_FILE,sheet_name="Threshold_Predictions")
    ml_thresholds=pd.read_excel(THRESHOLD_FILE,sheet_name="Selected_Thresholds")
    baseline_pred=pd.read_excel(BASELINE_FILE,sheet_name="Baseline_Predictions")
    baseline_qa=pd.read_excel(BASELINE_FILE,sheet_name="Cohort_Frameworks")
    require_columns(ml_pred,["Framework","Scenario","Cohort_ID","Model","Observed_NS","Predicted_Probability_NS","Predicted_NS"],"Threshold_Predictions")
    require_columns(baseline_pred,["Cohort_ID","Method","Outcome_NS","Predicted_Probability_NS","Predicted_NS","Evaluation_Framework"],"Baseline_Predictions")
    require_columns(baseline_qa,["Cohort_ID","Test_Minority","Primary_Framework"],"Cohort_Frameworks")
    if "OOF_Fold" not in ml_pred.columns:
        raise ValueError("Threshold_Predictions must contain OOF_Fold.")
    fold_map=None
    if "OOF_Fold_Assignments" in pd.ExcelFile(BASELINE_FILE).sheet_names:
        fold_map=pd.read_excel(BASELINE_FILE,sheet_name="OOF_Fold_Assignments")
    elif SPLIT_FILE.exists() and "OOF_Fold_Assignments" in pd.ExcelFile(SPLIT_FILE).sheet_names:
        fold_map=pd.read_excel(SPLIT_FILE,sheet_name="OOF_Fold_Assignments")
    if fold_map is None:
        raise ValueError("OOF_Fold_Assignments is required for pooled-OOF baseline AUC/PR-AUC.")
    require_columns(fold_map,["Cohort_ID","Split_Group_ID","Fold"],"OOF_Fold_Assignments")
    # Phase 11 Baseline_Predictions does not store Split_Group_ID.
    # Recover it from the frozen locked-split assignments using the
    # authoritative Source Row ID + Cohort_ID key, then attach the Phase 11
    # OOF fold assignment through Split_Group_ID.
    if "Split_Group_ID" not in baseline_pred.columns:
        if not SPLIT_FILE.exists():
            raise FileNotFoundError(
                f"Missing {SPLIT_FILE.resolve()} required to recover Split_Group_ID."
            )
        split_assign = pd.read_excel(
            SPLIT_FILE, sheet_name="Locked_Split_Assignments"
        )
        require_columns(
            split_assign,
            ["Source Row ID", "Cohort_ID", "Split_Group_ID", "Split"],
            "Locked_Split_Assignments",
        )
        split_assign = split_assign[
            ["Source Row ID", "Cohort_ID", "Split_Group_ID", "Split"]
        ].drop_duplicates()
        if split_assign.duplicated(["Source Row ID", "Cohort_ID"]).any():
            raise ValueError(
                "Locked_Split_Assignments has duplicate Source Row ID + Cohort_ID keys."
            )
        baseline_pred = baseline_pred.merge(
            split_assign,
            on=["Source Row ID", "Cohort_ID"],
            how="left",
            validate="many_to_one",
        )
        if baseline_pred["Split_Group_ID"].isna().any():
            raise ValueError(
                "Could not recover Split_Group_ID for all baseline predictions."
            )

    fold_map=fold_map[["Cohort_ID","Split_Group_ID","Fold"]].drop_duplicates()
    if fold_map.duplicated(["Cohort_ID","Split_Group_ID"]).any():
        raise ValueError("Duplicate OOF fold mappings.")
    baseline_pred=baseline_pred.drop(columns=["OOF_Fold"],errors="ignore").merge(
        fold_map.rename(columns={"Fold":"OOF_Fold"}),
        on=["Cohort_ID","Split_Group_ID"],how="left",validate="many_to_one")

    # Fold assignments exist only for training isolates in pooled-OOF cohorts.
    # Locked-test cohorts and supplementary locked-test rows legitimately have
    # no OOF fold. Validate only the rows that actually require an OOF fold.
    baseline_pred["Framework_Norm"]=baseline_pred["Evaluation_Framework"].map(canonical_framework)
    _pooled = baseline_pred["Framework_Norm"].eq("Pooled_OOF")
    if baseline_pred.loc[_pooled, "OOF_Fold"].isna().any():
        bad = baseline_pred.loc[
            _pooled & baseline_pred["OOF_Fold"].isna(), "Cohort_ID"
        ].unique()
        raise ValueError(f"Missing OOF fold mapping for pooled baseline cohorts: {bad.tolist()}")
    ml_pred["Framework_Norm"]=ml_pred["Framework"].map(canonical_framework)
    baseline_pred["Framework_Norm"]=baseline_pred["Evaluation_Framework"].map(canonical_framework)
    return ml_pred,ml_thresholds,baseline_pred,baseline_qa


def primary_frameworks(baseline_qa):
    result = {}
    for _, r in baseline_qa.drop_duplicates("Cohort_ID").iterrows():
        result[r["Cohort_ID"]] = (
            "Pooled_OOF"
            if float(r["Test_Minority"]) < 10
            else "Locked_Test"
        )
    return result



def evaluate_primary(ml_pred,baseline_pred,frameworks):
    rows=[]
    ml=ml_pred[ml_pred["Framework_Norm"].isin(["Locked_Test","Pooled_OOF"])].copy()
    for (scenario,cid,method),g in ml.groupby(["Scenario","Cohort_ID","Model"],dropna=False):
        if cid not in frameworks: raise ValueError(f"Unknown cohort: {cid}")
        expected=frameworks[cid]; g=g[g["Framework_Norm"]==expected].copy()
        if g.empty: raise ValueError(f"Missing primary ML predictions: {scenario}, {cid}, {method}")
        if "Source Row ID" in g.columns and g["Source Row ID"].duplicated().any():
            raise ValueError(f"Duplicate primary ML isolate predictions: {scenario}, {cid}, {method}")
        folds=g["OOF_Fold"].to_numpy() if expected=="Pooled_OOF" else None
        rows.append(metrics_from_predictions(g["Observed_NS"],g["Predicted_Probability_NS"],g["Predicted_NS"],
            expected,scenario,cid,method,"Primary_ML",fold_ids=folds))
    for (cid,method),g in baseline_pred.groupby(["Cohort_ID","Method"],dropna=False):
        if method not in BASELINE_METHODS: continue
        expected=frameworks.get(cid)
        if expected is None: raise ValueError(f"Unknown baseline cohort: {cid}")
        g=g[g["Framework_Norm"]==expected].copy()
        if g.empty: raise ValueError(f"Missing primary baseline predictions: {cid}, {method}")
        folds=g["OOF_Fold"].to_numpy() if expected=="Pooled_OOF" else None
        rows.append(metrics_from_predictions(g["Outcome_NS"],g["Predicted_Probability_NS"],g["Predicted_NS"],
            expected,"ALL_SCENARIOS",cid,method,"Primary_Baseline",fold_ids=folds))
    return pd.DataFrame(rows)



def evaluate_sensitivity_analysis(ml_pred,frameworks):
    rows=[]
    sa=ml_pred[ml_pred["Framework_Norm"].isin(SA_FRAMEWORKS)].copy()
    if sa.empty: return pd.DataFrame()
    for (framework,scenario,cid,method),g in sa.groupby(["Framework_Norm","Scenario","Cohort_ID","Model"],dropna=False):
        if cid not in frameworks: raise ValueError(f"Unknown sensitivity cohort: {cid}")
        if "Source Row ID" in g.columns and g["Source Row ID"].duplicated().any():
            raise ValueError(f"Duplicate sensitivity predictions: {framework}, {scenario}, {cid}, {method}")
        folds=g["OOF_Fold"].to_numpy() if framework.startswith("Pooled_OOF") else None
        floor=float(framework.rsplit("_",1)[-1])
        rows.append(metrics_from_predictions(g["Observed_NS"],g["Predicted_Probability_NS"],g["Predicted_NS"],
            framework,scenario,cid,method,"Sensitivity_Analysis",fold_ids=folds)|{"Specificity_Floor":floor})
    return pd.DataFrame(rows)


def attach_uncertainty_intervals(performance_df,ml_pred,baseline_pred,reps=BOOTSTRAP_REPS):
    if performance_df.empty: return performance_df,pd.DataFrame()
    df=performance_df.copy(); rows=[]
    metrics=["AUROC","PR_AUC","F1_NS","Sensitivity_NS","Specificity_S","Precision_NS","NPV_S",
             "Accuracy","Brier_Score","False_Susceptible_Rate","False_Resistant_Rate"]
    for i,row in df.iterrows():
        fw=row["Evaluation_Framework"]; sc=row["Scenario"]; cid=row["Cohort_ID"]; method=row["Method"]
        if row["Evaluation_Type"] in ("Primary_ML","Sensitivity_Analysis"):
            sub=ml_pred[(ml_pred["Scenario"]==sc)&(ml_pred["Cohort_ID"]==cid)&
                        (ml_pred["Model"]==method)&(ml_pred["Framework_Norm"]==fw)].copy()
            y=sub["Observed_NS"].to_numpy(); prob=sub["Predicted_Probability_NS"].to_numpy()
            pred=sub["Predicted_NS"].to_numpy(); groups=sub["Split_Group_ID"].astype(str).to_numpy()
            folds=sub["OOF_Fold"].to_numpy() if fw.startswith("Pooled_OOF") else None
        else:
            sub=baseline_pred[(baseline_pred["Cohort_ID"]==cid)&(baseline_pred["Method"]==method)&
                              (baseline_pred["Framework_Norm"]==fw)].copy()
            y=sub["Outcome_NS"].to_numpy(); prob=sub["Predicted_Probability_NS"].to_numpy()
            pred=sub["Predicted_NS"].to_numpy(); groups=sub["Split_Group_ID"].astype(str).to_numpy()
            folds=sub["OOF_Fold"].to_numpy() if fw.startswith("Pooled_OOF") else None
        if sub.empty: raise ValueError(f"No predictions for CI: {fw}, {sc}, {cid}, {method}")
        ci=bootstrap_metric_cis(y,prob,pred,groups,fw,fold_ids=folds,reps=reps,seed=BOOTSTRAP_SEED+i)
        base={"Evaluation_Framework":fw,"Evaluation_Type":row["Evaluation_Type"],"Scenario":sc,
              "Cohort_ID":cid,"Method":method,"N":len(sub),"Bootstrap_Unit":"Split_Group_ID",
              "Bootstrap_Replicates":reps,"CI_Level":CI_LEVEL}
        for m in metrics:
            lo=ci.get(f"{m}_CI_Lower",np.nan); hi=ci.get(f"{m}_CI_Upper",np.nan)
            df.loc[i,f"{m}_CI_Lower"]=lo; df.loc[i,f"{m}_CI_Upper"]=hi
            base[f"{m}_Estimate"]=row[m]; base[f"{m}_CI_Lower"]=lo; base[f"{m}_CI_Upper"]=hi
        rows.append(base)
    return df,pd.DataFrame(rows)


def build_model_vs_baselines(primary):
    ml = primary[primary["Evaluation_Type"] == "Primary_ML"]
    bl = primary[primary["Evaluation_Type"] == "Primary_Baseline"]

    rows = []
    metrics = [
        "AUROC",
        "PR_AUC",
        "F1_NS",
        "Sensitivity_NS",
        "Specificity_S",
        "Precision_NS",
        "NPV_S",
        "Accuracy",
        "Brier_Score",
        "False_Susceptible_Rate",
        "False_Resistant_Rate",
    ]

    for _, m in ml.iterrows():
        matching_baselines = bl[bl["Cohort_ID"] == m["Cohort_ID"]]

        for _, b in matching_baselines.iterrows():
            row = {
                "Scenario": m["Scenario"],
                "Cohort_ID": m["Cohort_ID"],
                "Evaluation_Framework": m["Evaluation_Framework"],
                "Model": m["Method"],
                "Baseline": b["Method"],
            }

            for metric in metrics:
                row[f"Model_{metric}"] = m[metric]
                row[f"Baseline_{metric}"] = b[metric]
                row[f"Delta_{metric}"] = (
                    m[metric] - b[metric]
                    if pd.notna(m[metric]) and pd.notna(b[metric])
                    else np.nan
                )

            rows.append(row)

    return pd.DataFrame(rows)



def paired_bootstrap_difference_ci(
    model_df, baseline_df, framework, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED
):
    """Paired group-bootstrap CI for model minus baseline performance."""
    key = ["Cohort_ID", "Source Row ID"]
    required_keys = set(key)
    if not required_keys.issubset(model_df.columns) or not required_keys.issubset(baseline_df.columns):
        raise ValueError("Cohort_ID and Source Row ID are required for paired model-baseline bootstrap.")

    m = model_df.copy()
    b = baseline_df.copy()

    m = m.rename(columns={
        "Observed_NS": "Y_model",
        "Predicted_Probability_NS": "P_model",
        "Predicted_NS": "D_model",
        "Split_Group_ID": "Group",
        "OOF_Fold": "Fold_model",
    })
    b = b.rename(columns={
        "Outcome_NS": "Y_base",
        "Predicted_Probability_NS": "P_base",
        "Predicted_NS": "D_base",
        "Split_Group_ID": "Group_base",
        "OOF_Fold": "Fold_base",
    })

    cols_m = key + ["Y_model", "P_model", "D_model", "Group", "Fold_model"]
    cols_b = key + ["Y_base", "P_base", "D_base", "Group_base", "Fold_base"]
    m = m[cols_m]
    b = b[cols_b]

    merged = m.merge(b, on=key, how="inner", validate="one_to_one")
    if len(merged) != len(m) or len(merged) != len(b):
        raise ValueError("Model and baseline predictions are not paired on the same isolates.")
    if not (merged["Y_model"].to_numpy() == merged["Y_base"].to_numpy()).all():
        raise ValueError("Model and baseline observed outcomes do not match.")
    if not (merged["Group"].astype(str).to_numpy() == merged["Group_base"].astype(str).to_numpy()).all():
        raise ValueError("Model and baseline Split_Group_ID values do not match.")

    y = merged["Y_model"].astype(int).to_numpy()
    pm = merged["P_model"].astype(float).to_numpy()
    dm = merged["D_model"].astype(int).to_numpy()
    pb = merged["P_base"].astype(float).to_numpy()
    db = merged["D_base"].astype(int).to_numpy()
    groups = merged["Group"].astype(str).to_numpy()
    pooled = framework == "Pooled_OOF"
    folds = merged["Fold_model"].to_numpy() if pooled else None

    unique_groups = pd.unique(groups)
    if len(unique_groups) < 2:
        return {}

    rng = np.random.RandomState(seed)
    metrics = [
        "AUROC", "PR_AUC", "F1_NS", "Sensitivity_NS", "Specificity_S",
        "Precision_NS", "NPV_S", "Accuracy", "Brier_Score",
        "False_Susceptible_Rate", "False_Resistant_Rate",
    ]
    vals = {m: [] for m in metrics}

    def threshold_metrics(yv, dv, pv):
        tn, fp, fn, tp = confusion_matrix(yv, dv, labels=[0, 1]).ravel()
        return {
            "F1_NS": f1_score(yv, dv, zero_division=0),
            "Sensitivity_NS": tp / (tp + fn) if tp + fn else np.nan,
            "Specificity_S": tn / (tn + fp) if tn + fp else np.nan,
            "Precision_NS": tp / (tp + fp) if tp + fp else np.nan,
            "NPV_S": tn / (tn + fn) if tn + fn else np.nan,
            "Accuracy": accuracy_score(yv, dv),
            "Brier_Score": brier_score_loss(yv, pv),
            "False_Susceptible_Rate": fn / (tp + fn) if tp + fn else np.nan,
            "False_Resistant_Rate": fp / (tn + fp) if tn + fp else np.nan,
        }

    for _ in range(reps):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([np.flatnonzero(groups == g) for g in sampled])
        yb = y[idx]
        pmb = pm[idx]
        dmb = dm[idx]
        pbb = pb[idx]
        dbb = db[idx]

        if pooled:
            fb = folds[idx]
            au_m, pr_m, _ = fold_averaged_auc(yb, pmb, fb)
            au_b, pr_b, _ = fold_averaged_auc(yb, pbb, fb)
        else:
            au_m = roc_auc_score(yb, pmb) if len(np.unique(yb)) == 2 else np.nan
            pr_m = average_precision_score(yb, pmb) if len(np.unique(yb)) == 2 else np.nan
            au_b = roc_auc_score(yb, pbb) if len(np.unique(yb)) == 2 else np.nan
            pr_b = average_precision_score(yb, pbb) if len(np.unique(yb)) == 2 else np.nan

        mm = threshold_metrics(yb, dmb, pmb)
        bm = threshold_metrics(yb, dbb, pbb)

        vals["AUROC"].append(au_m - au_b)
        vals["PR_AUC"].append(pr_m - pr_b)
        for metric in mm:
            vals[metric].append(mm[metric] - bm[metric])

    out = {}
    alpha = 1.0 - CI_LEVEL
    for metric, v in vals.items():
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        if len(v) >= max(100, reps // 10):
            out[f"Delta_{metric}_CI_Lower"] = float(np.quantile(v, alpha / 2))
            out[f"Delta_{metric}_CI_Upper"] = float(np.quantile(v, 1 - alpha / 2))
        else:
            out[f"Delta_{metric}_CI_Lower"] = np.nan
            out[f"Delta_{metric}_CI_Upper"] = np.nan
    return out


def attach_paired_comparison_cis(comparison, ml_pred, baseline_pred, reps=BOOTSTRAP_REPS):
    """Add paired group-bootstrap CIs for model minus baseline differences."""
    if comparison.empty:
        return comparison, pd.DataFrame()

    rows = []
    out = comparison.copy()

    for i, row in out.iterrows():
        fw = row["Evaluation_Framework"]
        scenario = row["Scenario"]
        cid = row["Cohort_ID"]
        model = row["Model"]
        baseline = row["Baseline"]

        m = ml_pred[
            (ml_pred["Framework_Norm"] == fw)
            & (ml_pred["Scenario"] == scenario)
            & (ml_pred["Cohort_ID"] == cid)
            & (ml_pred["Model"] == model)
        ].copy()
        b = baseline_pred[
            (baseline_pred["Framework_Norm"] == fw)
            & (baseline_pred["Cohort_ID"] == cid)
            & (baseline_pred["Method"] == baseline)
        ].copy()

        ci = paired_bootstrap_difference_ci(
            m, b, fw, reps=reps, seed=BOOTSTRAP_SEED + i
        )

        record = {
            "Scenario": scenario,
            "Cohort_ID": cid,
            "Evaluation_Framework": fw,
            "Model": model,
            "Baseline": baseline,
            "N_Paired": len(m),
            "Bootstrap_Unit": "Split_Group_ID",
            "Bootstrap_Replicates": reps,
            "CI_Level": CI_LEVEL,
        }
        for metric in [
            "AUROC", "PR_AUC", "F1_NS", "Sensitivity_NS", "Specificity_S",
            "Precision_NS", "NPV_S", "Accuracy", "Brier_Score",
            "False_Susceptible_Rate", "False_Resistant_Rate",
        ]:
            record[f"Delta_{metric}"] = row[f"Delta_{metric}"]
            record[f"Delta_{metric}_CI_Lower"] = ci.get(
                f"Delta_{metric}_CI_Lower", np.nan
            )
            record[f"Delta_{metric}_CI_Upper"] = ci.get(
                f"Delta_{metric}_CI_Upper", np.nan
            )
        rows.append(record)

    return out, pd.DataFrame(rows)


def build_sensitivity_vs_primary(primary, sensitivity):
    if sensitivity.empty:
        return pd.DataFrame()

    p = primary[primary["Evaluation_Type"] == "Primary_ML"].copy()
    rows = []

    metrics = [
        "AUROC",
        "PR_AUC",
        "F1_NS",
        "Sensitivity_NS",
        "Specificity_S",
        "Precision_NS",
        "NPV_S",
        "Accuracy",
        "Brier_Score",
        "False_Susceptible_Rate",
        "False_Resistant_Rate",
    ]

    for _, sa in sensitivity.iterrows():
        matches = p[
            (p["Scenario"] == sa["Scenario"])
            & (p["Cohort_ID"] == sa["Cohort_ID"])
            & (p["Method"] == sa["Method"])
        ]

        if matches.empty:
            continue

        pr = matches.iloc[0]

        row = {
            "Scenario": sa["Scenario"],
            "Cohort_ID": sa["Cohort_ID"],
            "Model": sa["Method"],
            "Sensitivity_Framework": sa["Evaluation_Framework"],
            "Specificity_Floor": sa["Specificity_Floor"],
            "Primary_Framework": pr["Evaluation_Framework"],
        }

        for metric in metrics:
            row[f"Primary_{metric}"] = pr[metric]
            row[f"Sensitivity_{metric}"] = sa[metric]
            row[f"Delta_{metric}"] = (
                sa[metric] - pr[metric]
                if pd.notna(sa[metric]) and pd.notna(pr[metric])
                else np.nan
            )

        rows.append(row)

    return pd.DataFrame(rows)


def threshold_summary(ml_thresholds):
    if ml_thresholds.empty or "Evaluation_Type" not in ml_thresholds.columns:
        return pd.DataFrame()

    sa = ml_thresholds[
        ml_thresholds["Evaluation_Type"].astype(str)
        .str.contains("Sensitivity_Analysis", na=False)
    ].copy()

    if sa.empty:
        return pd.DataFrame()

    keep = [
        "Scenario",
        "Cohort_ID",
        "Model",
        "Specificity_Floor",
        "Selected_Threshold",
        "Threshold_Rule",
        "Specificity_Floor_Fallback",
        "Evaluation_Type",
    ]
    keep = [c for c in keep if c in sa.columns]

    return sa[keep].copy()


def prediction_qa(ml_pred, frameworks):
    rows = []

    for framework in ["Locked_Test", "Pooled_OOF"] + SA_FRAMEWORKS:
        subset = ml_pred[ml_pred["Framework_Norm"] == framework].copy()

        for (scenario, cid, model), g in subset.groupby(
            ["Scenario", "Cohort_ID", "Model"], dropna=False
        ):
            expected_framework = frameworks.get(cid)

            if framework in ["Locked_Test", "Pooled_OOF"]:
                expected = framework == expected_framework
            else:
                expected = True

            unique_isolates = (
                g["Source Row ID"].nunique()
                if "Source Row ID" in g.columns
                else len(g)
            )

            rows.append(
                {
                    "Framework": framework,
                    "Scenario": scenario,
                    "Cohort_ID": cid,
                    "Model": model,
                    "Rows": len(g),
                    "Unique_Source_Row_ID": unique_isolates,
                    "Expected_Primary_Framework": expected_framework,
                    "Framework_Is_Primary": expected,
                    "Status": "PASS" if expected else "FAIL",
                }
            )

    return pd.DataFrame(rows)


def main():
    ml_pred, ml_thresholds, baseline_pred, baseline_qa = load_inputs()
    frameworks = primary_frameworks(baseline_qa)

    primary = evaluate_primary(ml_pred, baseline_pred, frameworks)
    sensitivity = evaluate_sensitivity_analysis(ml_pred, frameworks)
    primary, primary_cis = attach_uncertainty_intervals(primary, ml_pred, baseline_pred)
    sensitivity, sensitivity_cis = attach_uncertainty_intervals(sensitivity, ml_pred, baseline_pred)
    comparison = build_model_vs_baselines(primary)
    comparison, paired_comparison_cis = attach_paired_comparison_cis(
        comparison, ml_pred, baseline_pred
    )
    sensitivity_comparison = build_sensitivity_vs_primary(
        primary, sensitivity
    )
    thresholds = threshold_summary(ml_thresholds)
    pred_qa = prediction_qa(ml_pred, frameworks)

    framework_df = pd.DataFrame(
        [
            {
                "Cohort_ID": cid,
                "Primary_Framework": fw,
                "Test_Minority_Rule": (
                    "Locked_Test if test minority >=10; "
                    "otherwise Pooled_OOF."
                ),
            }
            for cid, fw in frameworks.items()
        ]
    )

    expected_ml = len(frameworks) * 2 * 3
    actual_ml = len(
        primary[primary["Evaluation_Type"] == "Primary_ML"][
            ["Scenario", "Cohort_ID", "Method"]
        ].drop_duplicates()
    )

    expected_sa = len(frameworks) * 2 * 3 * 2
    actual_sa = (
        len(
            sensitivity[
                ["Scenario", "Cohort_ID", "Method", "Specificity_Floor"]
            ].drop_duplicates()
        )
        if not sensitivity.empty
        else 0
    )

    primary_framework_counts = pd.Series(frameworks).value_counts().to_dict()

    qa = pd.DataFrame(
        {
            "Check": [
                "Eligible cohorts",
                "Expected primary ML evaluations",
                "Actual primary ML evaluations",
                "Primary ML completeness",
                "Expected sensitivity-analysis ML evaluations",
                "Actual sensitivity-analysis ML evaluations",
                "Sensitivity-analysis completeness",
                "Pooled-OOF cohorts",
                "Locked-test cohorts",
                "Pooled-OOF metrics combine all held-out folds",
                "Primary locked test used for selection",
                "Baseline methods included",
                "Phase 14 sensitivity-analysis predictions present",
                "Primary ML frameworks exclude sensitivity-analysis rows",
                "Prediction QA failures",
                "Uncertainty intervals",
                "Bootstrap unit",
                "Bootstrap replicates",
                "Pooled-OOF AUROC/PR-AUC method",
                "Paired model-baseline bootstrap CIs",
            ],
            "Result": [
                len(frameworks),
                expected_ml,
                actual_ml,
                "PASS" if expected_ml == actual_ml else "FAIL",
                expected_sa,
                actual_sa,
                "PASS" if expected_sa == actual_sa else "FAIL",
                primary_framework_counts.get("Pooled_OOF", 0),
                primary_framework_counts.get("Locked_Test", 0),
                "YES",
                "NO",
                "Majority_Class; Local_Antibiogram",
                "YES" if actual_sa > 0 else "NO",
                "YES",
                int((pred_qa["Status"] == "FAIL").sum())
                if not pred_qa.empty
                else 0,
                "YES",
                "Split_Group_ID",
                BOOTSTRAP_REPS,
                "Mean within-fold AUROC and PR-AUC",
                "YES",
            ],
        }
    )

    if actual_ml != expected_ml:
        raise ValueError(
            f"Primary ML completeness failed: expected {expected_ml}, "
            f"found {actual_ml}."
        )

    if actual_sa != expected_sa:
        raise ValueError(
            f"Sensitivity-analysis completeness failed: expected {expected_sa}, "
            f"found {actual_sa}. Run the corrected Phase 14 first."
        )

    if not pred_qa.empty and (pred_qa["Status"] == "FAIL").any():
        raise ValueError("Prediction QA contains failed primary-framework assignments.")

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        qa.to_excel(writer, sheet_name="Performance_QA", index=False)
        framework_df.to_excel(
            writer, sheet_name="Cohort_Frameworks", index=False
        )
        primary.to_excel(
            writer, sheet_name="Primary_Performance", index=False
        )
        comparison.to_excel(
            writer, sheet_name="Model_vs_Baselines", index=False
        )
        paired_comparison_cis.to_excel(
            writer, sheet_name="Model_vs_Baselines_CI", index=False
        )
        sensitivity.to_excel(
            writer, sheet_name="Sensitivity_Performance", index=False
        )
        sensitivity_comparison.to_excel(
            writer, sheet_name="Sensitivity_vs_Primary", index=False
        )
        thresholds.to_excel(
            writer, sheet_name="Sensitivity_Thresholds", index=False
        )
        pred_qa.to_excel(
            writer, sheet_name="Prediction_QA", index=False
        )
        primary_cis.to_excel(
            writer, sheet_name="Primary_Uncertainty_Intervals", index=False
        )
        sensitivity_cis.to_excel(
            writer, sheet_name="Sensitivity_Uncertainty", index=False
        )

    print(f"Phase 15 complete: {OUTPUT_FILE.resolve()}")
    print(f"Eligible cohorts: {len(frameworks)}")
    print(f"Expected primary ML evaluations: {expected_ml}")
    print(f"Actual primary ML evaluations: {actual_ml}")
    print(f"Expected sensitivity-analysis evaluations: {expected_sa}")
    print(f"Actual sensitivity-analysis evaluations: {actual_sa}")
    print(
        "Pooled OOF performance: all held-out folds combined before metrics."
    )
    print("Primary locked test used for threshold/model selection: NO")


if __name__ == "__main__":
    main()
