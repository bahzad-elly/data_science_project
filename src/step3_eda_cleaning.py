import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns

df = pd.read_csv("online_shoppers_intention.csv")
log = {}
log["rows_raw"] = len(df)
log["missing"] = int(df.isna().sum().sum())
log["dups"] = int(df.duplicated().sum())

# consistency checks
pairs = [("Administrative","Administrative_Duration"),("Informational","Informational_Duration"),("ProductRelated","ProductRelated_Duration")]
for c,d in pairs:
    log[f"{c}_zero_pages_but_duration"] = int(((df[c]==0)&(df[d]>0)).sum())
    log[f"{c}_pages_but_negative_duration"] = int((df[d]<0).sum())
log["bounce>exit"] = int((df.BounceRates>df.ExitRates).sum())
log["unknown_visitor_other"] = int((df.VisitorType=="Other").sum())
log["months_present"] = sorted(df.Month.unique())

# outliers (IQR) – flagged only
num = ["Administrative_Duration","Informational_Duration","ProductRelated_Duration","ProductRelated","PageValues"]
for c in num:
    q1,q3 = df[c].quantile([.25,.75]); i=q3-q1
    log[f"outliers_{c}"] = int(((df[c]>q3+1.5*i)).sum())

# cleaning
df = df.drop_duplicates().reset_index(drop=True)
df["Month"] = df["Month"].replace({"June":"Jun"})
df["Weekend"] = df["Weekend"].astype(int)
df["Revenue"] = df["Revenue"].astype(int)
for c in ["OperatingSystems","Browser","Region","TrafficType"]:
    df[c] = df[c].astype("category")
log["rows_clean"] = len(df)
log["revenue_rate_clean"] = round(df.Revenue.mean()*100,2)
df.to_csv("data/shoppers_clean.csv", index=False)

# figures
sns.set_theme(style="whitegrid")
fig,ax=plt.subplots(figsize=(4,4)); df.Revenue.value_counts().sort_index().plot.bar(ax=ax,color="steelblue")
ax.set_xticklabels(["No purchase","Purchase"],rotation=0); ax.set_title("Target: Revenue"); plt.tight_layout(); plt.savefig("figures/01_target.png",dpi=120); plt.close()

order=["Feb","Mar","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
r=df.groupby("Month").Revenue.mean().reindex(order)*100
fig,ax=plt.subplots(figsize=(7,4)); r.plot.bar(ax=ax,color="steelblue"); ax.set_ylabel("Conversion %"); ax.set_title("Purchase rate by month"); plt.tight_layout(); plt.savefig("figures/02_month.png",dpi=120); plt.close()

fig,ax=plt.subplots(figsize=(5,4)); (df.groupby("VisitorType").Revenue.mean()*100).plot.bar(ax=ax,color="steelblue"); ax.set_ylabel("Conversion %"); ax.set_title("Purchase rate by visitor type"); plt.xticks(rotation=0); plt.tight_layout(); plt.savefig("figures/03_visitor.png",dpi=120); plt.close()

fig,ax=plt.subplots(figsize=(9,7)); cm=df.select_dtypes("number").corr(); sns.heatmap(cm,ax=ax,cmap="coolwarm",center=0,annot=True,fmt=".1f",annot_kws={"size":6}); plt.tight_layout(); plt.savefig("figures/04_corr.png",dpi=120); plt.close()
log["corr_with_revenue"] = cm["Revenue"].drop("Revenue").sort_values(ascending=False).round(3).to_dict()

fig,axs=plt.subplots(1,3,figsize=(12,4))
for a,c in zip(axs,["PageValues","ProductRelated_Duration","ExitRates"]): sns.boxplot(data=df,x="Revenue",y=c,ax=a)
plt.tight_layout(); plt.savefig("figures/05_boxplots.png",dpi=120); plt.close()

for k,v in log.items(): print(k,":",v)
