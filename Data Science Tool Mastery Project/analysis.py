"""Data Science Tool Mastery Project
Tools: NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn
Dataset: Wine dataset (built into scikit-learn)
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# 1. Load data (Pandas)
wine = load_wine(as_frame=True)
df = wine.frame.copy()
df["target_name"] = df["target"].map(dict(enumerate(wine.target_names)))
info = {
    "rows": int(df.shape[0]), "cols": len(wine.feature_names),
    "missing": int(df.isna().sum().sum()),
    "class_counts": df["target_name"].value_counts().to_dict(),
}
df.describe().T.round(2).to_csv("summary_statistics.csv")

# 2. EDA (Matplotlib / Seaborn)
sns.set_theme(style="whitegrid")
ax = df["target_name"].value_counts().plot(kind="bar", color=["#2a6f97", "#61a5c2", "#a9d6e5"])
ax.set_title("Wine Class Distribution"); ax.set_xlabel("Class"); ax.set_ylabel("Samples")
plt.xticks(rotation=0); plt.tight_layout(); plt.savefig("images/class_distribution.png", dpi=150); plt.close()

plt.figure(figsize=(9, 7))
sns.heatmap(df[wine.feature_names].corr(), cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": .7})
plt.title("Feature Correlation Heatmap"); plt.tight_layout()
plt.savefig("images/correlation_heatmap.png", dpi=150); plt.close()

sns.boxplot(data=df, x="target_name", y="alcohol", hue="target_name", palette="Blues", legend=False)
plt.title("Alcohol Content by Wine Class"); plt.xlabel("Class"); plt.tight_layout()
plt.savefig("images/alcohol_boxplot.png", dpi=150); plt.close()

# 3. Modelling (Scikit-learn)
X, y = wine.data, wine.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}
results = {}
for name, m in models.items():
    cv = cross_val_score(m, X_train, y_train, cv=5)
    m.fit(X_train, y_train)
    pred = m.predict(X_test)
    results[name] = {"cv_mean": round(float(cv.mean()), 4), "cv_std": round(float(cv.std()), 4),
                     "test_acc": round(float(accuracy_score(y_test, pred)), 4)}
    if name == "Random Forest":
        rf_pred = pred
        print(classification_report(y_test, pred, target_names=wine.target_names))

ConfusionMatrixDisplay(confusion_matrix(y_test, rf_pred), display_labels=wine.target_names).plot(cmap="Blues")
plt.title("Random Forest - Confusion Matrix"); plt.tight_layout()
plt.savefig("images/confusion_matrix.png", dpi=150); plt.close()

imp = pd.Series(models["Random Forest"].feature_importances_, index=wine.feature_names).sort_values().tail(8)
imp.plot(kind="barh", color="#2a6f97"); plt.title("Top 8 Feature Importances (Random Forest)")
plt.tight_layout(); plt.savefig("images/feature_importance.png", dpi=150); plt.close()

info["results"] = results
info["top_features"] = list(imp.index[::-1][:5])
json.dump(info, open("results.json", "w"), indent=2)
print(json.dumps(info, indent=2))
