"""Stage 7 step 2: comparison tables and figures from validation results (training portion only)."""
import json, itertools, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve, average_precision_score, roc_auc_score
import step5_models as m
OUT = m.ROOT / "data/stage7"; V = OUT / "validation"
MODELS = ["LogisticRegression", "DecisionTree", "RandomForest", "CatBoost"]
MET = ["average_precision", "f1", "precision", "recall", "roc_auc", "balanced_accuracy"]
import sys
scns = sys.argv[1:] or ["E2", "R"]
for scn in scns:
    f = pd.read_csv(V / f"fold_metrics_{scn}.csv"); oof = pd.read_csv(V / f"oof_predictions_{scn}.csv")
    g = f.groupby("model")[MET + ["threshold"]].agg(["mean", "std"]).loc[MODELS]
    g.columns = [f"{a}_{b}" for a, b in g.columns]; g.round(4).to_csv(OUT / f"comparison_{scn}.csv")
    cm = f.groupby("model")[["tn", "fp", "fn", "tp"]].sum().loc[MODELS]; cm.to_csv(OUT / f"confusion_matrix_pooled_{scn}.csv")
    cmf = f.groupby("model")[["tn", "fp", "fn", "tp"]].agg(["mean", "std"]).loc[MODELS]; cmf.columns = [f"{a}_{b}" for a, b in cmf.columns]; cmf.round(2).to_csv(OUT / f"confusion_matrix_per_fold_{scn}.csv")
    rows = []
    for a, b in itertools.combinations(MODELS, 2):
        for met in ["average_precision", "roc_auc", "f1"]:
            x = f[f.model == a].sort_values("outer")[met].values - f[f.model == b].sort_values("outer")[met].values
            rows.append(dict(scenario=scn, model_a=a, model_b=b, metric=met, mean_diff=x.mean(), sd_diff=x.std(ddof=1), folds_a_higher=int((x > 0).sum()),
                             t_like=x.mean() / (x.std(ddof=1) / np.sqrt(5)) if x.std(ddof=1) > 0 else np.nan))
    pd.DataFrame(rows).round(4).to_csv(OUT / f"paired_comparison_{scn}.csv", index=False)
    pooled = {mo: dict(ap=average_precision_score(oof[oof.model == mo].y, oof[oof.model == mo].proba), auc=roc_auc_score(oof[oof.model == mo].y, oof[oof.model == mo].proba)) for mo in MODELS}
    json.dump(pooled, open(OUT / f"pooled_oof_{scn}.json", "w"), indent=1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5)); base = oof.y.mean()
    for mo in MODELS:
        d = oof[oof.model == mo]; pr, rc, _ = precision_recall_curve(d.y, d.proba); fp_, tp_, _ = roc_curve(d.y, d.proba)
        ax[0].plot(rc, pr, label=f"{mo} (AP {pooled[mo]['ap']:.3f})"); ax[1].plot(fp_, tp_, label=f"{mo} (AUC {pooled[mo]['auc']:.3f})")
    ax[0].axhline(base, ls=":", c="gray"); ax[0].set(xlabel="Recall", ylabel="Precision", title=f"Precision-Recall, out-of-fold, {scn}")
    ax[1].plot([0, 1], [0, 1], ls=":", c="gray"); ax[1].set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC, out-of-fold, {scn}")
    for a_ in ax: a_.legend(fontsize=8); a_.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(OUT / f"curves_validation_{scn}.png", dpi=130); plt.close()
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
    for a_, mo in zip(ax, MODELS):
        r = cm.loc[mo]; M = np.array([[r.tn, r.fp], [r.fn, r.tp]]); a_.imshow(M, cmap="Blues")
        for i, j in itertools.product(range(2), range(2)): a_.text(j, i, int(M[i, j]), ha="center", va="center", color="black")
        a_.set(title=mo, xticks=[0, 1], yticks=[0, 1], xticklabels=["pred 0", "pred 1"], yticklabels=["true 0", "true 1"])
    plt.suptitle(f"Pooled out-of-fold confusion matrices (sum of 5 folds), {scn}"); plt.tight_layout(); plt.savefig(OUT / f"confusion_validation_{scn}.png", dpi=130); plt.close()
    print("==", scn); print(g.round(3).to_string()); print(cm.to_string())
    print(pd.DataFrame(rows).round(3).to_string())
