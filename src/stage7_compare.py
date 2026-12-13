"""Stage 7 step 1: validation-only model comparison (training portion only; the test set is never touched here).
For each scenario x model it re-fits the model with the hyper-parameters and threshold that Stage 6 froze in each outer fold
(chosen from inner CV on T_k only), predicts V_k, and stores OOF probabilities + confusion matrices. It then checks that the
re-computed AP/F1 reproduce the saved Stage 6 numbers (reproducibility proof)."""
import sys, json
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix
import step5_models as m, nested_cv as ncv
import stage7_e4_run as e4

OUT = m.ROOT / "data/stage7"; S6 = m.ROOT / "data/stage6/results"; AUD = m.ROOT / "data/stage6_audit/lr_extended"
MODELS = ["LogisticRegression", "DecisionTree", "RandomForest", "CatBoost"]


def source(scn, model):
    """Saved fold metrics (best_candidate, threshold) of the run that Stage 7 uses for this scenario/model."""
    if scn == "E4": return pd.read_csv(m.ROOT / f"data/stage7/e4/{model}/fold_metrics.csv")
    exp = {"E2": "E2_without_pagevalues", "R": "R"}[scn]
    if model == "LogisticRegression": return pd.read_csv(AUD / exp / "fold_metrics.csv")        # corrected (extended C grid)
    return pd.read_csv(S6 / f"{exp}__{model}/fold_metrics.csv")


def pipeline(scn, model):
    if scn == "E4": return e4.build(model)
    return m.build_infold_models(True, scn == "R", True)[model]


def run(scn, model, Xtr, ytr):
    src = source(scn, model); rows, oof, cms = [], [], []
    for k, (tr, va) in enumerate(m.outer_folds(Xtr, ytr)):
        params = json.loads(src.best_candidate[k]); thr = float(src.threshold[k])
        est = ncv.fresh_estimator(lambda: pipeline(scn, model), params).fit(Xtr.iloc[tr], ytr.iloc[tr])
        p = est.predict_proba(Xtr.iloc[va])[:, 1]; yv = ytr.iloc[va].values
        r = ncv.default_assess_metrics(yv, p, thr); cm = confusion_matrix(yv, (p >= thr).astype(int), labels=[0, 1])
        rows.append(dict(scenario=scn, model=model, outer=k, **r, tn=cm[0, 0], fp=cm[0, 1], fn=cm[1, 0], tp=cm[1, 1],
                         saved_AP=src.average_precision[k], saved_F1=src.f1[k]))
        oof.append(pd.DataFrame(dict(scenario=scn, model=model, outer=k, row=Xtr.index[va], y=yv, proba=p, threshold=thr)))
    return pd.DataFrame(rows), pd.concat(oof)


if __name__ == "__main__":
    scenarios = sys.argv[1:] or ["E2", "R"]
    LOG = m.ROOT / "data/test_set_access_log.txt"; log0 = LOG.read_text() if LOG.exists() else None   # unchanged during this training-only run
    assert not [k for k in m.test_access_surface() if k.startswith(("stage7_compare.py", "stage7_e4_run.py", "nested_cv.py"))]
    Xtr, ytr = m.load_train_raw(); m.assert_train_only(Xtr)
    (OUT / "validation").mkdir(parents=True, exist_ok=True)
    for scn in scenarios:
        fm, oo = [], []
        for model in MODELS:
            a, b = run(scn, model, Xtr, ytr); fm.append(a); oo.append(b)
            print(scn, model, "AP", round(a.average_precision.mean(), 4), "saved", round(a.saved_AP.mean(), 4),
                  "max|dAP|", float((a.average_precision - a.saved_AP).abs().max()), flush=True)
        pd.concat(fm).to_csv(OUT / f"validation/fold_metrics_{scn}.csv", index=False)
        pd.concat(oo).to_csv(OUT / f"validation/oof_predictions_{scn}.csv", index=False)
    assert (LOG.read_text() if LOG.exists() else None) == log0, "test access log changed during validation run"
