import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("data/shoppers_clean.csv")

# ---------- Feature engineering ----------
eps = 1e-9
df["TotalPages"] = df.Administrative + df.Informational + df.ProductRelated
df["TotalDuration"] = df.Administrative_Duration + df.Informational_Duration + df.ProductRelated_Duration
df["AvgTimePerPage"] = df.TotalDuration / (df.TotalPages + eps)
df["ProductPageShare"] = df.ProductRelated / (df.TotalPages + eps)
df["ProductTimeShare"] = df.ProductRelated_Duration / (df.TotalDuration + eps)
df["AvgProductTime"] = df.ProductRelated_Duration / (df.ProductRelated + eps)
df["BounceExitGap"] = df.ExitRates - df.BounceRates
df["HasPageValue"] = (df.PageValues > 0).astype(int)
df["IsReturning"] = (df.VisitorType == "Returning_Visitor").astype(int)
df["IsNew"] = (df.VisitorType == "New_Visitor").astype(int)
df["NearSpecialDay"] = (df.SpecialDay > 0).astype(int)
for c in ["ProductRelated_Duration","Administrative_Duration","Informational_Duration","PageValues","TotalDuration"]:
    df["log_"+c] = np.log1p(df[c])
season = {"Feb":"Winter","Dec":"Winter","Mar":"Spring","May":"Spring","Jun":"Summer","Jul":"Summer","Aug":"Summer","Sep":"Autumn","Oct":"Autumn","Nov":"Autumn"}
df["Season"] = df.Month.map(season)
df["IsNov"] = (df.Month == "Nov").astype(int)   # peak month (Black Friday)

# ---------- Encoding ----------
# Browser/Region/OS/TrafficType are IDs, not quantities: one-hot only the frequent TrafficType values, group the rest
top_tt = df.TrafficType.value_counts().head(5).index
df["TrafficGroup"] = np.where(df.TrafficType.isin(top_tt), "T"+df.TrafficType.astype(str), "T_other")
cat = ["Month","VisitorType","TrafficGroup","Season"]
X = pd.get_dummies(df.drop(columns=["Revenue","OperatingSystems","Browser","Region","TrafficType"]), columns=cat, dtype=int)
y = df.Revenue
print("features after engineering+encoding:", X.shape[1])

# ---------- Selection (fit on TRAIN only to avoid leakage) ----------
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# 1) drop near-duplicate features (|corr|>0.95), keep the first
corr = Xtr.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
drop_corr = [c for c in upper.columns if (upper[c] > 0.95).any()]
Xtr_f = Xtr.drop(columns=drop_corr)
print("dropped for corr>0.95:", drop_corr)

# 2) importance by Mutual Information and Random Forest
mi = pd.Series(mutual_info_classif(Xtr_f, ytr, random_state=42), index=Xtr_f.columns)
rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=3, random_state=42, n_jobs=-1).fit(Xtr_f, ytr)
rfi = pd.Series(rf.feature_importances_, index=Xtr_f.columns)
rank = pd.DataFrame({"MI":mi, "RF":rfi})
rank["score"] = rank.MI.rank(pct=True)*0.5 + rank.RF.rank(pct=True)*0.5
rank = rank.sort_values("score", ascending=False)

# 3) keep features with RF importance >= 0.01 OR top 20 by combined rank
selected = sorted(set(rank.index[:20]) | set(rank.index[rank.RF >= 0.01]), key=lambda c: -rank.score[c])
print("selected:", len(selected)); print(rank.loc[selected].round(4).to_string())
rank.round(5).to_csv("data/feature_ranking.csv")

# save
final = pd.concat([X[selected], y], axis=1)
final.to_csv("data/shoppers_features.csv", index=False)
pd.Series(selected).to_csv("data/selected_features.csv", index=False, header=["feature"])

top = rank.loc[selected].head(15)[::-1]
fig, ax = plt.subplots(1,2, figsize=(11,5.5))
ax[0].barh(top.index, top.RF, color="steelblue"); ax[0].set_title("Random Forest importance")
ax[1].barh(top.index, top.MI, color="gray"); ax[1].set_title("Mutual information"); ax[1].set_yticklabels([])
plt.tight_layout(); plt.savefig("figures/06_feature_importance.png", dpi=120)
