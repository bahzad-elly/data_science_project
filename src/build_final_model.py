"""Stage 8: rebuild the FROZEN Stage-7 final model (Random Forest, scenario E2) and save it with joblib.
Uses ONLY the training portion and the frozen configuration in data/stage7/final_config.json (referenced by data/final_model_selection.json).
No tuning, no test-set access. Writes models/final_random_forest.joblib and models/final_model_meta.json."""
import json, hashlib, datetime, platform
import numpy as np, pandas as pd, joblib, sklearn
import step5_models as m, nested_cv as ncv

ROOT = m.ROOT
sel = json.loads((ROOT / "data/final_model_selection.json").read_text())
cfg = json.loads((ROOT / sel["config"]).read_text())
assert sel["model"] == "RandomForest" and sel["selected_from"] == "validation" and cfg["scenario"] == "E2_without_pagevalues"
Xtr, ytr = m.load_train_raw(); m.assert_train_only(Xtr)
assert len(Xtr) == cfg["n_train"] == 9764


def build():
    base = m.build_infold_models(True, False, True)["RandomForest"]         # E2: no PageValues family, view B, class-weighted
    return ncv.fresh_estimator(lambda: base, cfg["best_candidate"])          # frozen hyper-parameters, no search


model = build().fit(Xtr, ytr)
selected = list(model.named_steps["select"].selected_)
assert selected == cfg["selected_features"], "selected features differ from the frozen Stage-7 configuration"
clf = model.named_steps["clf"]
assert (clf.n_estimators, clf.max_depth, clf.min_samples_leaf) == (500, None, 5)
# determinism: a second fit must give identical predictions
p1 = model.predict_proba(Xtr)[:, 1]; p2 = build().fit(Xtr, ytr).predict_proba(Xtr)[:, 1]
assert np.allclose(p1, p2), "refit not deterministic"
out = ROOT / "models"; out.mkdir(exist_ok=True)
joblib.dump(model, out / "final_random_forest.joblib", compress=3)
re = joblib.load(out / "final_random_forest.joblib")
assert np.allclose(re.predict_proba(Xtr)[:, 1], p1), "loaded model differs"
ct = re.named_steps["prep"]; names = []
for nm, tr, cols in ct.transformers_:
    if nm == "remainder": continue
    names += [f"nominal:{n}" for n in tr.get_feature_names_out(cols)] if nm == "nom" else list(cols)   # prefix: Month_May exists as a binary AND as a one-hot level
assert len(names) == len(clf.feature_importances_)
imp = pd.Series(clf.feature_importances_, index=names).sort_values(ascending=False)
imp.rename("importance").to_csv(out / "final_model_feature_importance.csv")
meta = dict(model="RandomForest", scenario=cfg["scenario"], threshold=cfg["threshold"], hyperparameters=cfg["best_candidate"],
            n_train=len(Xtr), positive_rate_train=float(ytr.mean()), selected_features=selected, n_selected=len(selected),
            input_columns=list(Xtr.columns), categorical_levels={c: sorted(Xtr[c].astype(str).unique().tolist()) for c in m.NOMINAL},
            numeric_ranges={c: [float(Xtr[c].min()), float(Xtr[c].max())] for c in Xtr.columns if c not in m.NOMINAL and Xtr[c].dtype != object},
            sklearn=sklearn.__version__, python=platform.python_version(), built=datetime.datetime.now().isoformat(timespec="seconds"),
            train_pred_mean=float(p1.mean()), note="Rebuilt from frozen config on the training portion only; test set not accessed.")
(out / "final_model_meta.json").write_text(json.dumps(meta, indent=1))
print("saved", (out / "final_random_forest.joblib").stat().st_size, "bytes; selected", len(selected)); print(imp.head(8).round(4).to_string())
