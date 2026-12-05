"""
Real-World Dataset Analysis Project
Dataset: Breast Cancer Wisconsin (Diagnostic) - 569 samples, 30 numeric features
Steps: load -> inspect -> clean/preprocess -> EDA + visualizations -> insights
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

sns.set_theme(style="whitegrid")
FIG = "figs/"
PAL = {"Benign": "#2a9d8f", "Malignant": "#e76f51"}

# 1. Load
data = load_breast_cancer(as_frame=True)
df = data.frame.copy()
# in sklearn: target 0 = malignant, 1 = benign -> make labels readable
df["diagnosis"] = df["target"].map({0: "Malignant", 1: "Benign"})
df = df.drop(columns="target")
features = [c for c in df.columns if c != "diagnosis"]

# 2. Inspect
print("shape:", df.shape)
print("missing values:", int(df.isna().sum().sum()))
print("duplicate rows:", int(df.duplicated().sum()))
print(df["diagnosis"].value_counts())
print(df.groupby("diagnosis")[["mean radius","mean area","mean concavity","mean texture"]].mean().round(2))

# 3. Clean / preprocess
df = df.drop_duplicates().reset_index(drop=True)
# outliers (IQR rule) - counted, kept (genuine clinical measurements)
Q1, Q3 = df[features].quantile(.25), df[features].quantile(.75)
IQR = Q3 - Q1
out_counts = ((df[features] < Q1-1.5*IQR) | (df[features] > Q3+1.5*IQR)).sum().sort_values(ascending=False)
print("top outlier cols:\n", out_counts.head(5))
# multicollinearity
corr = df[features].corr()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
drop_cols = [c for c in upper.columns if (upper[c].abs() > 0.95).any()]
print("highly correlated (>0.95) dropped:", len(drop_cols), drop_cols)
reduced = [c for c in features if c not in drop_cols]
# scaling
scaled = pd.DataFrame(StandardScaler().fit_transform(df[reduced]), columns=reduced)

# 4. Visualizations
# 4.1 class balance
fig, ax = plt.subplots(figsize=(5,4))
order = ["Benign","Malignant"]
sns.countplot(data=df, x="diagnosis", order=order, palette=PAL, hue="diagnosis", legend=False, ax=ax)
for p in ax.patches:
    ax.annotate(int(p.get_height()), (p.get_x()+p.get_width()/2, p.get_height()), ha="center", va="bottom")
ax.set_title("Class distribution"); ax.set_xlabel(""); ax.set_ylabel("Patients")
plt.tight_layout(); plt.savefig(FIG+"fig1_class.png", dpi=150); plt.close()

# 4.2 histograms by diagnosis
fig, axes = plt.subplots(1,3, figsize=(12,3.8))
for ax, col in zip(axes, ["mean radius","mean texture","mean concavity"]):
    sns.histplot(data=df, x=col, hue="diagnosis", hue_order=order, palette=PAL, kde=True, element="step", ax=ax)
    ax.set_title(col.title())
plt.tight_layout(); plt.savefig(FIG+"fig2_hist.png", dpi=150); plt.close()

# 4.3 boxplots
fig, axes = plt.subplots(1,3, figsize=(12,3.8))
for ax, col in zip(axes, ["mean area","mean perimeter","mean concave points"]):
    sns.boxplot(data=df, x="diagnosis", y=col, order=order, palette=PAL, hue="diagnosis", legend=False, ax=ax)
    ax.set_title(col.title()); ax.set_xlabel("")
plt.tight_layout(); plt.savefig(FIG+"fig3_box.png", dpi=150); plt.close()

# 4.4 correlation heatmap of the 10 'mean' features
mean_cols = [c for c in features if c.startswith("mean")]
fig, ax = plt.subplots(figsize=(8,6.5))
sns.heatmap(df[mean_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size":7}, ax=ax)
ax.set_title("Correlation of mean features")
plt.tight_layout(); plt.savefig(FIG+"fig4_corr.png", dpi=150); plt.close()

# 4.5 scatter
fig, ax = plt.subplots(figsize=(6,4.5))
sns.scatterplot(data=df, x="mean radius", y="mean concave points", hue="diagnosis", hue_order=order, palette=PAL, alpha=.7, ax=ax)
ax.set_title("Radius vs concave points")
plt.tight_layout(); plt.savefig(FIG+"fig5_scatter.png", dpi=150); plt.close()

# 4.6 correlation with target
y = (df["diagnosis"]=="Malignant").astype(int)
tcorr = df[features].corrwith(y).sort_values()
top = pd.concat([tcorr.head(5), tcorr.tail(5)])
fig, ax = plt.subplots(figsize=(7,4.5))
ax.barh(top.index, top.values, color=["#2a9d8f" if v<0 else "#e76f51" for v in top.values])
ax.set_title("Correlation of features with malignancy"); ax.set_xlabel("Pearson r")
plt.tight_layout(); plt.savefig(FIG+"fig6_target.png", dpi=150); plt.close()
print("top corr with malignancy:\n", tcorr.abs().sort_values(ascending=False).head(6).round(3))

# 5. Quick baseline (optional)
Xtr, Xte, ytr, yte = train_test_split(scaled, y, test_size=.2, random_state=42, stratify=y)
clf = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
pred = clf.predict(Xte)
print("baseline accuracy:", round(accuracy_score(yte, pred),4))
print(confusion_matrix(yte, pred))

# stats table for report
summ = df.groupby("diagnosis")[["mean radius","mean texture","mean area","mean concavity"]].mean().round(2)
summ.to_csv("summary.csv")
print(summ)
print("mean-feature desc:\n", df[["mean radius","mean texture","mean area","mean smoothness"]].describe().round(2))
