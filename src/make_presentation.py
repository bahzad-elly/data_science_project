"""Stage 10: build presentation/Final_Presentation.pptx from the SAVED project outputs (no model is trained or evaluated here).
    python src/make_presentation.py
Charts are drawn from data/stage7/*.csv|json and test_predictions.csv; screenshots come from `dashboard.py --selftest`."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

ROOT = Path(__file__).resolve().parents[1]; S7 = ROOT / "data/stage7"; PRES = ROOT / "presentation"; FIGS = PRES / "figures"; FIGS.mkdir(parents=True, exist_ok=True)
SHOT = PRES / "screenshots_web"
BLUE, GREY, DARK = "#4472A8", "#9AA3AE", "#1F3B5C"
MODELS = ["LogisticRegression", "DecisionTree", "RandomForest", "CatBoost"]; LAB = ["Logistic\nRegression", "Decision\nTree", "Random\nForest", "CatBoost"]
T = json.loads((S7 / "test_results.json").read_text()); CMP = {s: pd.read_csv(S7 / f"comparison_{s}.csv").set_index("model").loc[MODELS] for s in ["E2", "R", "E4"]}
for k, v in dict(tn=1488, fp=571, fn=125, tp=257).items(): assert T[k] == v      # the values quoted in the brief
assert (round(T["average_precision"], 3), round(T["roc_auc"], 3), round(T["f1"], 3), round(T["precision"], 3), round(T["recall"], 3)) == (0.373, 0.786, 0.425, 0.310, 0.673)


# ---------------- charts (from saved numbers) ----------------
def charts():
    d = CMP["E2"]; cols = [DARK if m == "RandomForest" else BLUE for m in MODELS]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for a, met, ttl in [(ax[0], "average_precision", "Average Precision (higher = better; chance 0.156)"), (ax[1], "roc_auc", "ROC-AUC (0.5 = chance)")]:
        a.bar(range(4), d[met + "_mean"], yerr=d[met + "_std"], color=cols, capsize=3); a.set_xticks(range(4)); a.set_xticklabels(LAB, fontsize=9); a.set_ylim(0, 1); a.set_title(ttl, fontsize=10)
        for i, v in enumerate(d[met + "_mean"]): a.text(i, v + 0.04, f"{v:.3f}", ha="center", fontsize=9)
    fig.suptitle("Cross-validation, scenario E2 (mean ± sd over 5 folds, training portion)", fontsize=10); fig.tight_layout(); fig.savefig(FIGS / "cv_ap_auc_E2.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 3.4)); w = 0.26
    for j, (met, lab, c) in enumerate([("precision", "Precision", GREY), ("recall", "Recall", BLUE), ("f1", "F1", DARK)]):
        ax.bar(np.arange(4) + (j - 1) * w, d[met + "_mean"], w, yerr=d[met + "_std"], label=lab, color=c, capsize=2)
    ax.set_xticks(range(4)); ax.set_xticklabels(LAB, fontsize=9); ax.set_ylim(0, 1); ax.set_ylabel("Score (0-1)"); ax.legend(fontsize=8); ax.set_title("Precision, Recall, F1 at the tuned threshold (E2, cross-validation)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIGS / "cv_prf_E2.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 3.8)); w = 0.26
    for j, (s, c, lab) in enumerate([("E2", DARK, "E2 primary (no PageValues)"), ("R", GREY, "R secondary (with PageValues)"), ("E4", BLUE, "E4 supplementary (no PageValues/ExitRates/BounceRates)")]):
        ax.bar(np.arange(4) + (j - 1) * w, CMP[s]["average_precision_mean"], w, yerr=CMP[s]["average_precision_std"], label=lab, color=c, capsize=2)
    ax.set_xticks(range(4)); ax.set_xticklabels(LAB, fontsize=9); ax.set_ylim(0, 1); ax.set_ylabel("Average Precision (cross-validation mean)"); ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("Scenario comparison: PageValues carries most of the signal", fontsize=10); fig.tight_layout(); fig.savefig(FIGS / "scenarios_ap.png", dpi=150); plt.close(fig)
    cm = np.array([[T["tn"], T["fp"]], [T["fn"], T["tp"]]]); fig, ax = plt.subplots(figsize=(4.6, 4.0)); ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2): ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=16, color="white" if cm[i, j] > 900 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Predicted\nno purchase", "Predicted\npurchase"], yticklabels=["Actual\nno purchase", "Actual\npurchase"], title="Final test confusion matrix (threshold 0.45)")
    fig.tight_layout(); fig.savefig(FIGS / "test_confusion.png", dpi=150); plt.close(fig)
    p = pd.read_csv(S7 / "test_predictions.csv"); fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    pr, rc, _ = precision_recall_curve(p.y, p.proba); ax[0].plot(rc, pr, color=BLUE); ax[0].axhline(p.y.mean(), ls=":", c=GREY); ax[0].set(xlabel="Recall", ylabel="Precision", title=f"Precision-Recall (test), AP = {T['average_precision']:.3f}")
    f_, t_, _ = roc_curve(p.y, p.proba); ax[1].plot(f_, t_, color=BLUE); ax[1].plot([0, 1], [0, 1], ls=":", c=GREY); ax[1].set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC (test), AUC = {T['roc_auc']:.3f}")
    for a in ax: a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIGS / "test_curves.png", dpi=150); plt.close(fig)
    clean = pd.read_csv(ROOT / "data/shoppers_clean.csv"); vc = clean.Revenue.value_counts().sort_index(); fig, ax = plt.subplots(figsize=(4.6, 3.6))
    b = ax.bar(["No purchase", "Purchase"], vc.values, color=[GREY, BLUE])
    for r, v in zip(b, vc.values): ax.text(r.get_x() + r.get_width() / 2, v, f"{v:,}\n({v / vc.sum():.1%})", ha="center", va="bottom", fontsize=9)
    ax.set(ylabel="Sessions", ylim=(0, vc.max() * 1.25), title="Class distribution (12,205 sessions)"); fig.tight_layout(); fig.savefig(FIGS / "class_dist.png", dpi=150); plt.close(fig)


# ---------------- pptx helpers ----------------
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5); BL = prs.slide_layouts[6]
RGB = lambda h: RGBColor.from_string(h.lstrip("#"))


def slide(title, notes=""):
    s = prs.slides.add_slide(BL); tb = s.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.9)); p = tb.text_frame.paragraphs[0]
    p.text = title; p.font.size = Pt(32); p.font.bold = True; p.font.color.rgb = RGB(DARK); p.font.name = "Calibri"
    ln = s.shapes.add_connector(1, Inches(0.6), Inches(1.2), Inches(12.7), Inches(1.2)); ln.line.color.rgb = RGB(GREY)
    if notes: s.notes_slide.notes_text_frame.text = notes
    return s


def bullets(s, items, x=0.6, y=1.45, w=12.1, h=5.5, size=20):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        lvl = 1 if it.startswith("  ") else 0; t = it.strip()
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.text = ("• " if lvl == 0 else "– ") + t; p.level = lvl
        p.font.size = Pt(size - 3 * lvl); p.font.name = "Calibri"; p.space_after = Pt(6); p.font.color.rgb = RGB("#222222")
    return tb


def pic(s, path, x, y, w=None, h=None):
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    return s.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)


def table(s, rows, x, y, w, colw=None, size=14, h=0.4):
    sh = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h * len(rows))); tb = sh.table
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = tb.cell(i, j); c.text = str(v); para = c.text_frame.paragraphs[0]; para.font.size = Pt(size); para.font.name = "Calibri"
            if i == 0: para.font.bold = True; para.font.color.rgb = RGB("#FFFFFF"); c.fill.solid(); c.fill.fore_color.rgb = RGB(DARK)
            else: c.fill.solid(); c.fill.fore_color.rgb = RGB("#F2F4F7" if i % 2 else "#FFFFFF"); para.font.color.rgb = RGB("#222222")
    if colw:
        for j, cw in enumerate(colw): tb.columns[j].width = Inches(cw)
    return tb


def foot(s, text):
    tb = s.shapes.add_textbox(Inches(0.6), Inches(6.95), Inches(12.1), Inches(0.4)); p = tb.text_frame.paragraphs[0]; p.text = text; p.font.size = Pt(12); p.font.italic = True; p.font.color.rgb = RGB("#555555")


def build():
    d = CMP["E2"]
    s = slide("Predicting Online Shoppers' Purchase Intention", "Introduce yourself, the task (predict whether a shopping session ends in a purchase), the final model (Random Forest) and the one-sentence result.")
    bullets(s, ["Binary classification of online-shopping sessions: purchase / no purchase", "Final model: Random Forest (scenario E2, without PageValues)",
                f"Final test result: Average Precision {T['average_precision']:.3f}, ROC-AUC {T['roc_auc']:.3f}, F1 {T['f1']:.3f}", "Data Science course project - Stages 1 to 10"], y=2.2, size=24)
    foot(s, "All numbers come from saved project outputs; the test set was opened once.")

    s = slide("1. Problem definition and why it matters", "Explain the business question and why imbalance matters; mention the application (targeted help, planning), but be careful: we have not validated live use.")
    bullets(s, ["Question: from a shopping session's summary, does it end in a purchase (Revenue = 1)?", "Why it matters: understand which browsing behaviour goes with buying; support analysis of online shops",
                "Challenge: only about 1 session in 6.4 is a purchase (15.6 %) - accuracy alone would be misleading", "Therefore: Average Precision (primary), ROC-AUC, F1, precision and recall",
                "Prediction target in this project: completed-session summaries (not yet live prediction)"])

    s = slide("2. Dataset", "Source: UCI Machine Learning Repository, Sakar et al. 2019. Mention 12,330 sessions, 18 attributes, one year, ten months present.")
    bullets(s, ["UCI 'Online Shoppers Purchasing Intention' data set (Sakar & Kastro, 2018; Sakar et al., 2019), CC BY 4.0", "12,330 sessions x 18 attributes, no missing values; 10 numeric + 8 categorical/binary",
                "Page counts and durations (administrative, informational, product), BounceRates, ExitRates, PageValues, SpecialDay, month, visitor type, weekend, system/traffic codes",
                "BounceRates, ExitRates, PageValues are Google Analytics page-level metrics", "Split: 80 % training (9,764) / 20 % test (2,441), stratified, seed 42"], w=7.0, size=18)
    pic(s, FIGS / "class_dist.png", 8.0, 1.8, w=4.8)

    s = slide("3. Data cleaning and exploratory analysis", "125 exact duplicates removed. EDA used all rows (disclose this). Show correlations: PageValues strongest, ExitRates negative.")
    bullets(s, ["125 exact duplicate rows removed -> 12,205 sessions; 'June' -> 'Jun'; no missing values", "Outliers (very long sessions) are plausible and were kept", "Only 10 months occur (no January, April)",
                "PageValues is the strongest correlate of Revenue (0.5); ExitRates is negative", "BounceRates/ExitRates and ProductRelated/duration are highly correlated (0.9)",
                "Disclosure: the EDA computed label-conditional statistics on ALL rows, including rows later held out as test"], w=6.6, size=17)
    pic(s, ROOT / "figures/05_boxplots.png", 7.3, 1.7, w=5.7)

    s = slide("4. Feature engineering and selection", "Engineered ratios/logs/indicators. Selection happens INSIDE every cross-validation fold so labels of validation rows are never used. Final model uses 21 features + 6 categorical.")
    bullets(s, ["Engineered: totals, average time per page, product-page share, log durations, 'BounceExitGap', month/season/visitor indicators",
                "Selection (inside each training fold): drop |corr| > 0.95 -> rank by mutual information + Random Forest importance -> top 20 (+ strong RF features)",
                "6 categorical columns passed separately (one-hot / native for CatBoost)", "Final model: 21 selected features; PageValues family removed beforehand (scenario E2)",
                "Most important: ExitRates, product-page time/count, BounceExitGap, average time per page"], size=19)

    s = slide("5. The four models", "Give one sentence for each. Mention class weights and that tuning budgets differ.")
    table(s, [["Model", "Idea", "Settings tuned (inner CV)"],
              ["Logistic Regression", "Linear score, sigmoid link, L2 penalty", "C: 11 values (0.0001-10)"],
              ["Decision Tree", "One tree of Gini splits", "max_depth, min_samples_leaf (12)"],
              ["Random Forest", "Average of many randomised trees", "trees, depth, leaf size (12 of 18)"],
              ["CatBoost", "Gradient-boosted trees, native categories", "depth, learning rate, L2 (12 of 27)"]], 0.6, 1.6, 12.1, [2.8, 5.2, 4.1], size=16, h=0.62)
    foot(s, "All models: class-balanced weights, same features/pipeline, same folds. Unequal search budgets are documented.")

    s = slide("6. Random Forest - how it works (mathematics)", "Walk through: bootstrap, random feature subsets, Gini gain, averaging, class weights, threshold. Variance formula explains why averaging helps.")
    bullets(s, ["Tree b is grown on a bootstrap sample of the n training sessions; at each split only m = sqrt(p) random features are considered",
                "Gini impurity of a node: i(t) = 1 - sum_k p_k(t)^2;  split gain: Δ = i(t) - (n_L/n_t) i(t_L) - (n_R/n_t) i(t_R)",
                "Forest score: p̂(x) = (1/B) Σ_b p̂_b(x), B = 500 trees; p̂_b = (weighted) share of buyers in the leaf reached by x",
                "Averaging reduces variance: Var = ρσ² + (1-ρ)σ²/B  (random subsets lower the correlation ρ between trees)",
                "Class weights w_c = n / (2 n_c): buyers 3.2, non-buyers 0.59 -> the score is not a calibrated probability",
                "Decision: predict 'purchase' if p̂(x) ≥ 0.45 (threshold fixed from inner CV); min_samples_leaf = 5, unlimited depth"], size=19)

    s = slide("7. Training and validation methodology", "Nested CV: outer 5 folds estimate performance; inner 3 folds tune. Selection, scaling inside pipeline; thresholds from inner out-of-fold predictions. Test set opened once.")
    bullets(s, ["Stratified 80/20 split; the test set stays closed during all model development", "Nested cross-validation on the training portion: 5 outer folds (assessment) x 3 inner folds (tuning)",
                "Feature selection, encoding and scaling are inside the pipeline -> fitted on training parts only (no leakage)", "Tuning metric: Average Precision (inner folds only); threshold: best F1 on inner out-of-fold predictions",
                "Identical folds for all models and scenarios; paired fold-wise comparisons", "Results reported as mean ± standard deviation over the 5 outer folds"], size=19)

    s = slide("8. A key scientific issue: PageValues", "PageValues is built from purchases (Google Analytics). Availability and the aggregation window are unknown. So E2 is primary, R is secondary, E4 is supplementary.")
    bullets(s, ["PageValues = Google Analytics page-level value, computed from sessions that ended in a purchase", "Not shown to be a direct copy of the label (959 non-buyers have PageValues > 0; 298 buyers have 0)",
                "But whether it is available when a prediction is needed, and whether the session's own purchase is included, cannot be verified",
                "Three scenarios, same folds: E2 without PageValues (PRIMARY) | R with PageValues (secondary) | E4 without PageValues, ExitRates, BounceRates (supplementary)",
                "R results must not be presented as real-world performance"], size=19)

    s = slide("9. Model comparison - cross-validation (primary scenario E2)", "Two tiers: RF and CatBoost clearly above LR and DT. RF vs CatBoost is a tie. These are validation numbers, not test numbers.")
    pic(s, FIGS / "cv_ap_auc_E2.png", 0.5, 1.4, w=7.4)
    rows = [["Model", "AP", "F1", "Prec.", "Recall"]] + [[LAB[i].replace("\n", " "), f"{d.average_precision_mean.iloc[i]:.3f}±{d.average_precision_std.iloc[i]:.3f}", f"{d.f1_mean.iloc[i]:.3f}",
                                                          f"{d.precision_mean.iloc[i]:.3f}", f"{d.recall_mean.iloc[i]:.3f}"] for i in range(4)]
    table(s, rows, 8.0, 1.6, 5.0, [1.6, 1.2, 0.7, 0.75, 0.75], size=12, h=0.45)
    pic(s, FIGS / "cv_prf_E2.png", 4.0, 4.4, w=5.2)
    bullets(s, ["RF/CatBoost beat LR/DT by 0.05-0.065 AP in 5/5 folds", "RF vs CatBoost: ΔAP 0.006 (tie)"], x=0.6, y=5.0, w=3.4, h=1.6, size=14)

    s = slide("10. Scenario comparison (cross-validation)", "Without PageValues AP falls from about 0.75 to 0.38; E4 costs only about 0.02 more. Model ordering is the same everywhere.")
    pic(s, FIGS / "scenarios_ap.png", 0.6, 1.4, w=8.0)
    bullets(s, ["Removing PageValues: AP 0.75 -> 0.38 (ROC-AUC 0.93 -> 0.78)", "Also removing ExitRates and BounceRates: about -0.02 AP more", "Same tiers in all scenarios: RF ≈ CatBoost > LR, DT"], x=8.8, y=1.6, w=4.2, size=16)

    s = slide("11. Final model selection", "State the rule written before the decision. Say clearly that RF and CatBoost are tied and the choice is practical.")
    bullets(s, ["Selected: Random Forest, scenario E2", "Rule (written before selection): primary scenario E2, primary metric Average Precision, ties decided by stability and practical cost",
                "RF 0.380 vs CatBoost 0.374 AP (difference 0.006, inside fold noise) -> practically tied",
                "RF chosen for: about 6x cheaper tuning, only scikit-learn needed, stable hyper-parameter family, higher recall",
                "Not selected: CatBoost (tied, costlier), Logistic Regression and Decision Tree (≥ 0.05 lower AP in all 5 folds)",
                "Final configuration frozen on the training data: 500 trees, unlimited depth, min_samples_leaf 5, threshold 0.45"], size=19)

    s = slide("12. Final test results (single evaluation)", "The test set was opened once for the selected model. Values agree with cross-validation. Intervals are bootstrap intervals on test sample noise.")
    table(s, [["Metric", "Test", "95 % interval", "CV (E2)"]] + [[n, f"{T[k]:.3f}", f"{T[k + '_ci95'][0]:.3f}-{T[k + '_ci95'][1]:.3f}", f"{d.loc['RandomForest', k + '_mean']:.3f}"]
              for n, k in [("Average Precision", "average_precision"), ("ROC-AUC", "roc_auc"), ("F1", "f1"), ("Precision", "precision"), ("Recall", "recall")]], 0.6, 1.6, 5.8, [2.2, 1.0, 1.6, 1.0], size=15, h=0.5)
    pic(s, FIGS / "test_curves.png", 6.6, 1.5, w=6.4)
    bullets(s, ["2,441 held-out sessions, 382 buyers (15.6 %)", "Test ≈ cross-validation: no sign of overfitting", "Modest performance: AP 0.373 vs chance 0.156"], x=0.6, y=4.9, w=5.8, size=16)
    foot(s, "FINAL TEST RESULTS (threshold 0.45). Cross-validation column = training-portion estimate, shown for comparison.")

    s = slide("13. Confusion matrix interpretation", "Explain each cell. Precision 0.31 means about 2.2 false alarms per true buyer. Recall 0.67. Threshold trade-off.")
    pic(s, FIGS / "test_confusion.png", 0.6, 1.5, w=5.4)
    bullets(s, ["TP 257: buyers correctly flagged;  FN 125: buyers missed", "FP 571: non-buyers flagged;  TN 1,488: correctly ignored", f"Recall = 257 / 382 = {T['recall']:.3f};  Precision = 257 / 828 = {T['precision']:.3f}",
                "About 2.2 false alarms per true buyer", "Lower threshold: more buyers found, more false alarms; higher threshold: the opposite", "Right threshold depends on the costs of a missed buyer vs a wasted action"],
            x=6.3, y=1.6, w=6.6, size=18)

    s = slide("14. Dashboard demonstration", "Show tabs in order: overview, EDA, comparison, final test, then predict one example and one invalid input. Say the score is not a probability.")
    pic(s, SHOT / "08_final.png", 0.5, 1.4, w=6.2); pic(s, SHOT / "09_predict.png", 6.9, 1.4, w=6.2)
    foot(s, "Python (Flask) web dashboard: overview, teacher requirements, EDA, features, model, comparison, scenarios, final test, prediction with input validation, limitations.")

    s = slide("15. Limitations and future work", "Be upfront: PageValues/ExitRates/BounceRates availability, completed sessions only, uncalibrated scores, tie with CatBoost, Stage 3 label exposure.")
    bullets(s, ["PageValues (and ExitRates, BounceRates) availability at prediction time is unresolved -> E2 primary", "Completed-session totals: real-time prediction is not validated", "Scores are not calibrated probabilities (class weights)",
                "Random Forest ≈ CatBoost; unequal tuning budgets", "Stage 3 EDA looked at labels of all rows, including later test rows (no feature or rule derived from it)", "One shop, about 10 months, no time-based split",
                "Future: obtain session timestamps/definitions, partial-session data, calibration, cost-based threshold, time-based validation"], size=18)

    s = slide("16. Conclusion", "Summarise in four sentences. Then invite questions.")
    bullets(s, ["Complete pipeline: data, cleaning, features, four models, nested CV, final test, dashboard", "Random Forest (without PageValues) reaches test AP 0.373, ROC-AUC 0.786, F1 0.425 - about 2.4x the chance level",
                "Most predictive signal in the data (PageValues) may not be available when a prediction is needed", "Honest scope: completed sessions, uncalibrated scores, tied with CatBoost",
                "Everything is reproducible: saved folds, configuration, model file, dashboard"], size=21)
    prs.save(PRES / "Final_Presentation.pptx"); print("slides:", len(prs.slides))


if __name__ == "__main__":
    charts(); build()
