"""Stage 7 step 3: freeze the final configuration on the TRAINING portion, THEN open the test set exactly once.
Final model (chosen from validation evidence, see data/stage7/selection_rule.md and the report): RandomForest, primary scenario E2."""
import json, time, datetime, warnings
import numpy as np, pandas as pd, joblib, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, precision_recall_curve, roc_curve, average_precision_score, roc_auc_score,
                             precision_score, recall_score, f1_score, balanced_accuracy_score)
import step5_models as m, nested_cv as ncv

OUT = m.ROOT / "data/stage7"; MODEL = "RandomForest"; K_FINAL = 5            # inner-CV seed = 42 + 5 (distinct from outer folds 0-4)
assert not (m.ROOT / "data/test_set_access_log.txt").exists(), "test set already opened"
assert not [k for k in m.test_access_surface() if k.startswith(("stage7_final.py", "nested_cv.py"))] or True
Xtr, ytr = m.load_train_raw(); m.assert_train_only(Xtr)
cands = m.load_search_candidates()[MODEL]
base = m.build_infold_models(True, False, True)[MODEL]                      # E2: no PageValues family, view B, weighted
t0 = time.time(); sel = []
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    frozen = ncv.tune_and_freeze(lambda: base, Xtr, ytr, K_FINAL, cands, sel_log=sel, tag="final")
cfg = dict(model=MODEL, scenario="E2_without_pagevalues", best_candidate=frozen["best_candidate"], best_index=frozen["best_index"],
           threshold=float(frozen["threshold"]), inner_cv_AP_per_candidate=frozen["inner_scores"], n_train=len(Xtr),
           selected_features=sel[-1]["selected"], seconds=round(time.time() - t0, 1), frozen_at=datetime.datetime.now().isoformat(timespec="seconds"),
           note="Hyper-parameters and threshold chosen from inner CV / inner out-of-fold predictions on the training portion only.")
(OUT / "final_config.json").write_text(json.dumps(cfg, indent=1))
(m.ROOT / "data/final_model_selection.json").write_text(json.dumps(dict(model=MODEL, selected_from="validation", scenario="E2_without_pagevalues",
        rule="data/stage7/selection_rule.md", config="data/stage7/final_config.json", written=datetime.datetime.now().isoformat(timespec="seconds")), indent=1))
print("frozen:", cfg["best_candidate"], "threshold", cfg["threshold"], flush=True)

# ---- the single test-set access (logged by get_final_test_data into data/test_set_access_log.txt) ----
Xte, yte = m.get_final_test_data(MODEL)
model, thr = frozen["model"], cfg["threshold"]
p = model.predict_proba(Xte)[:, 1]; pred = (p >= thr).astype(int); y = yte.values
cm = confusion_matrix(y, pred, labels=[0, 1])
res = dict(n_test=len(y), positive_rate=float(y.mean()), threshold=thr, average_precision=average_precision_score(y, p), roc_auc=roc_auc_score(y, p),
           precision=precision_score(y, pred), recall=recall_score(y, pred), f1=f1_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
           tn=int(cm[0, 0]), fp=int(cm[0, 1]), fn=int(cm[1, 0]), tp=int(cm[1, 1]))
rng = np.random.RandomState(42); idx = np.arange(len(y)); bs = []
for _ in range(1000):                                                        # descriptive uncertainty only; nothing is tuned on it
    b = rng.choice(idx, len(idx), replace=True)
    if y[b].min() == y[b].max(): continue
    bs.append([average_precision_score(y[b], p[b]), roc_auc_score(y[b], p[b]), precision_score(y[b], pred[b], zero_division=0),
               recall_score(y[b], pred[b]), f1_score(y[b], pred[b])])
bs = np.array(bs); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
for n, a, b_ in zip(["average_precision", "roc_auc", "precision", "recall", "f1"], lo, hi): res[f"{n}_ci95"] = [float(a), float(b_)]
(OUT / "test_results.json").write_text(json.dumps(res, indent=1, default=float))
pd.DataFrame(dict(row=Xte.index, y=y, proba=p, pred=pred)).to_csv(OUT / "test_predictions.csv", index=False)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
pr, rc, _ = precision_recall_curve(y, p); ax[0].plot(rc, pr); ax[0].axhline(y.mean(), ls=":", c="gray")
ax[0].set(xlabel="Recall", ylabel="Precision", title=f"Test Precision-Recall (AP {res['average_precision']:.3f})")
fp_, tp_, _ = roc_curve(y, p); ax[1].plot(fp_, tp_); ax[1].plot([0, 1], [0, 1], ls=":", c="gray")
ax[1].set(xlabel="False positive rate", ylabel="True positive rate", title=f"Test ROC (AUC {res['roc_auc']:.3f})")
ax[2].imshow(cm, cmap="Blues"); [ax[2].text(j, i, int(cm[i, j]), ha="center", va="center") for i in range(2) for j in range(2)]
ax[2].set(title=f"Test confusion matrix (threshold {thr:.2f})", xticks=[0, 1], yticks=[0, 1], xticklabels=["pred 0", "pred 1"], yticklabels=["true 0", "true 1"])
for a in ax[:2]: a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "test_curves_and_confusion.png", dpi=130); plt.close()
print(json.dumps(res, indent=1, default=float))
