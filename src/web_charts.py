"""Charts for the Flask dashboard. Every chart is drawn from SAVED project outputs (data/stage7/*, data/shoppers_clean.csv, models/*);
nothing is trained or evaluated here. Called once at start-up by dashboard_flask.py."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[1]; S7 = ROOT / "data/stage7"; MOD = ROOT / "models"
NAVY, BLUE, SOFT, GREY, LIGHT = "#1F3B5C", "#3B73B9", "#9DB7D5", "#A9B2BD", "#E6EAF0"
MODELS = ["LogisticRegression", "DecisionTree", "RandomForest", "CatBoost"]
LAB = ["Logistic\nRegression", "Decision\nTree", "Random\nForest", "CatBoost"]
SCEN_NAME = {"E2": "E2 · without PageValues (primary)", "R": "R · with PageValues (secondary)", "E4": "E4 · without PageValues, ExitRates, BounceRates (supplementary)"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#C9D1DB", "axes.labelcolor": "#334155", "xtick.color": "#475569", "ytick.color": "#475569",
                     "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlecolor": "#1F3B5C", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#EEF1F5", "axes.axisbelow": True, "figure.facecolor": "white"})


def _save(fig, path): fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def build_all(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    T = json.loads((S7 / "test_results.json").read_text()); CMP = {s: pd.read_csv(S7 / f"comparison_{s}.csv").set_index("model").loc[MODELS] for s in ["E2", "R", "E4"]}
    cols = [NAVY if m == "RandomForest" else BLUE for m in MODELS]
    # class distribution
    vc = pd.read_csv(ROOT / "data/shoppers_clean.csv").Revenue.value_counts().sort_index(); fig, ax = plt.subplots(figsize=(5.2, 3.3))
    b = ax.bar(["No purchase", "Purchase"], vc.values, color=[GREY, BLUE], width=0.55)
    for r, v in zip(b, vc.values): ax.text(r.get_x() + r.get_width() / 2, v + 150, f"{v:,}  ({v / vc.sum():.1%})", ha="center", fontsize=9, color="#334155")
    ax.set(ylabel="Number of sessions", ylim=(0, vc.max() * 1.18), title="Class distribution (12,205 cleaned sessions)"); ax.grid(axis="x", visible=False); _save(fig, out / "class_dist.png")
    # cross-validation charts, one set per scenario
    for s, d in CMP.items():
        fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.5]})
        for ax, met, ttl, yl in [(axs[0], "average_precision", "Average Precision", "Average Precision (0–1)"), (axs[1], "roc_auc", "ROC-AUC", "ROC-AUC (0.5 = chance)")]:
            ax.bar(range(4), d[met + "_mean"], yerr=d[met + "_std"], color=cols, capsize=3, width=0.62, error_kw={"ecolor": "#475569", "lw": 1})
            for i, v in enumerate(d[met + "_mean"]): ax.text(i, v + d[met + "_std"].iloc[i] + 0.02, f"{v:.3f}", ha="center", fontsize=8.5, color="#334155")
            ax.set_xticks(range(4)); ax.set_xticklabels(LAB, fontsize=8); ax.set(title=ttl, ylabel=yl, ylim=(0, 1.05)); ax.grid(axis="x", visible=False)
        w = 0.26
        for j, (met, lab, c) in enumerate([("precision", "Precision", GREY), ("recall", "Recall", BLUE), ("f1", "F1", NAVY)]):
            axs[2].bar(np.arange(4) + (j - 1) * w, d[met + "_mean"], w, yerr=d[met + "_std"], label=lab, color=c, capsize=2, error_kw={"ecolor": "#475569", "lw": 1})
        axs[2].set_xticks(range(4)); axs[2].set_xticklabels(LAB, fontsize=8); axs[2].set(title="Precision · Recall · F1 (tuned threshold)", ylabel="Score (0–1)", ylim=(0, 1.05)); axs[2].legend(fontsize=8, frameon=False, ncol=3, loc="upper left"); axs[2].grid(axis="x", visible=False)
        fig.suptitle(f"Cross-validation · {SCEN_NAME[s]} · mean ± sd over 5 outer folds (training portion)", fontsize=10, color="#475569", y=1.0)
        _save(fig, out / f"cv_{s}.png")
    # scenarios
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.9)); w = 0.26
    for ax, met, yl in [(axs[0], "average_precision", "Average Precision (CV mean)"), (axs[1], "roc_auc", "ROC-AUC (CV mean)")]:
        for j, (s, c) in enumerate([("E2", NAVY), ("R", GREY), ("E4", SOFT)]):
            ax.bar(np.arange(4) + (j - 1) * w, CMP[s][met + "_mean"], w, yerr=CMP[s][met + "_std"], label=SCEN_NAME[s].split(" (")[0], color=c, capsize=2, error_kw={"ecolor": "#475569", "lw": 1})
        ax.set_xticks(range(4)); ax.set_xticklabels(LAB, fontsize=8); ax.set(ylabel=yl, ylim=(0, 1.05)); ax.grid(axis="x", visible=False)
    axs[0].set_title("Average Precision by scenario"); axs[1].set_title("ROC-AUC by scenario")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(out / "scenarios.png", dpi=140); plt.close(fig)
    # feature importance of the final model
    imp = pd.read_csv(MOD / "final_model_feature_importance.csv", index_col=0).importance.head(12)[::-1]; fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.barh([i.replace("nominal:", "") for i in imp.index], imp.values, color=BLUE, height=0.65); ax.grid(axis="y", visible=False)
    for i, v in enumerate(imp.values): ax.text(v + 0.001, i, f"{v:.3f}", va="center", fontsize=8, color="#334155")
    ax.set(title="Final Random Forest · top 12 features", xlabel="Impurity-based importance (all features sum to 1)"); _save(fig, out / "importance.png")
    # test curves + confusion
    p = pd.read_csv(S7 / "test_predictions.csv"); fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9))
    pr, rc, _ = precision_recall_curve(p.y, p.proba); axs[0].plot(rc, pr, color=BLUE, lw=1.8); axs[0].axhline(p.y.mean(), ls=":", c=GREY); axs[0].text(0.62, p.y.mean() + 0.02, "chance level 0.156", fontsize=8, color="#64748B")
    axs[0].set(xlabel="Recall (share of buyers found)", ylabel="Precision (share of flagged who buy)", title=f"Precision–Recall · test · AP = {T['average_precision']:.3f}")
    f_, t_, _ = roc_curve(p.y, p.proba); axs[1].plot(f_, t_, color=BLUE, lw=1.8); axs[1].plot([0, 1], [0, 1], ls=":", c=GREY)
    axs[1].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title=f"ROC · test · AUC = {T['roc_auc']:.3f}"); _save(fig, out / "test_curves.png")
    cm = np.array([[T["tn"], T["fp"]], [T["fn"], T["tp"]]]); fig, ax = plt.subplots(figsize=(4.8, 4.0)); ax.imshow(cm, cmap="Blues"); ax.grid(False)
    for i in range(2):
        for j in range(2): ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=15, fontweight="bold", color="white" if cm[i, j] > 900 else NAVY)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Predicted\nno purchase", "Predicted\npurchase"], yticklabels=["Actual\nno purchase", "Actual\npurchase"], title=f"Confusion matrix · test · threshold {T['threshold']}")
    for sp in ax.spines.values(): sp.set_visible(False)
    _save(fig, out / "test_confusion.png")
    # CV vs test for the final model
    d = CMP["E2"].loc["RandomForest"]; keys = [("average_precision", "Avg Precision"), ("roc_auc", "ROC-AUC"), ("f1", "F1"), ("precision", "Precision"), ("recall", "Recall")]
    fig, ax = plt.subplots(figsize=(7.6, 3.8)); x = np.arange(len(keys))
    ax.bar(x - 0.18, [d[k + "_mean"] for k, _ in keys], 0.34, yerr=[d[k + "_std"] for k, _ in keys], color=SOFT, label="Cross-validation (E2, mean ± sd)", capsize=3, error_kw={"ecolor": "#475569", "lw": 1})
    ax.bar(x + 0.18, [T[k] for k, _ in keys], 0.34, color=NAVY, label="Final test (single evaluation)")
    for i, (k, _) in enumerate(keys): ax.text(i + 0.18, T[k] + 0.015, f"{T[k]:.3f}", ha="center", fontsize=8.5, color=NAVY)
    ax.set_xticks(x); ax.set_xticklabels([n for _, n in keys]); ax.set(ylim=(0, 1), ylabel="Score (0–1)", title="Random Forest · cross-validation vs final test"); ax.legend(frameon=False, fontsize=8.5, loc="upper left"); ax.grid(axis="x", visible=False)
    _save(fig, out / "cv_vs_test.png")


if __name__ == "__main__":
    build_all(ROOT / "src/web/static/charts"); print("charts written")
