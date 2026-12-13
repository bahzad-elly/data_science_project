"""Builds audit tables from (a) the extended-C LR run and (b) EXISTING Stage 6 fold metrics (no re-fitting). Training data only."""
import json, numpy as np, pandas as pd
import step5_models as m
A = m.ROOT / "data/stage6_audit"; S = m.ROOT / "data/stage6"
C_GRID = json.load(open(A / "lr_extended/run_config.json"))["c_grid"]
rows, curve = [], []
for exp in ["R", "E1_unweighted", "E2_without_pagevalues", "E3_view_A"]:
    new = pd.read_csv(A / f"lr_extended/{exp}/fold_metrics.csv"); old = pd.read_csv(S / f"results/{exp}__LogisticRegression/fold_metrics.csv")
    cand = pd.read_csv(A / f"lr_extended/{exp}/candidate_results.csv")
    cand["C"] = cand.params.map(lambda s: json.loads(s)["clf__C"])
    for k in range(5):
        rows.append(dict(experiment=exp, outer=k, old_best_C=json.loads(old.best_candidate[k])["clf__C"], new_best_C=json.loads(new.best_candidate[k])["clf__C"],
                         new_at_lower_boundary=json.loads(new.best_candidate[k])["clf__C"] == min(C_GRID), new_at_upper_boundary=json.loads(new.best_candidate[k])["clf__C"] == max(C_GRID),
                         old_outer_AP=old.average_precision[k], new_outer_AP=new.average_precision[k], old_outer_F1=old.f1[k], new_outer_F1=new.f1[k],
                         new_threshold=new.threshold[k], old_threshold=old.threshold[k]))
    g = cand.groupby("C").inner_mean_average_precision.agg(["mean", "std"]).reset_index(); g.insert(0, "experiment", exp); curve.append(g)
pd.DataFrame(rows).to_csv(A / "lr_best_C_per_fold.csv", index=False)
cv = pd.concat(curve); cv.rename(columns={"mean": "inner_AP_mean_over_outer_folds", "std": "inner_AP_sd_over_outer_folds"}).to_csv(A / "lr_inner_AP_by_C.csv", index=False)
r = pd.DataFrame(rows)
print(r.groupby("experiment").agg(old_AP=("old_outer_AP", "mean"), new_AP=("new_outer_AP", "mean"), old_F1=("old_outer_F1", "mean"), new_F1=("new_outer_F1", "mean")).round(4))
print(r[["experiment", "outer", "old_best_C", "new_best_C", "new_at_lower_boundary", "new_threshold"]].to_string())
print(cv.pivot(index="C", columns="experiment", values="mean").round(4))
# PageValues with/without on identical folds, from existing results (R vs E2)
f = pd.concat([pd.read_csv(p) for p in (S / "results").glob("*/fold_metrics.csv")])
f = f[f.experiment.isin(["R", "E2_without_pagevalues"])]
met = ["average_precision", "roc_auc", "precision", "recall", "f1", "balanced_accuracy"]
tab = f.groupby(["model", "experiment"])[met].agg(["mean", "std"]).round(4); tab.to_csv(A / "pagevalues_with_vs_without.csv")
w = f[f.experiment == "R"].set_index(["model", "outer"])[met]; wo = f[f.experiment == "E2_without_pagevalues"].set_index(["model", "outer"])[met]
assert (w.index == wo.index).all()
dd = (wo - w).groupby(level=0).agg(["mean", "std"]).round(4); dd.to_csv(A / "pagevalues_paired_difference.csv"); print(tab.to_string()); print(dd.to_string())
# identical-fold proof: same validation sizes per fold
print((f[f.experiment == "R"].groupby("outer").n_val.first().values == f[f.experiment != "R"].groupby("outer").n_val.first().values).all())
