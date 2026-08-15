import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve

X = pd.read_csv("secom.data", sep=r"\s+", header=None, na_values="NaN")
labels = pd.read_csv("secom_labels.data", sep=r"\s+", header=None,
                      names=["label", "timestamp"])

X.columns = [f"sensor_{i}" for i in range(X.shape[1])]
df = X.copy()
df["label"] = labels["label"]

print(df.shape)
print(df["label"].value_counts())

missing_pct = df.isna().mean().sort_values(ascending=False)
print(missing_pct.head(20))

keep_cols = missing_pct[missing_pct < 0.4].index
df_clean = df[keep_cols]

variances = df_clean.drop(columns="label").var()
near_constant = variances[variances < 1e-6].index
df_clean = df_clean.drop(columns=near_constant)

print(f"Kept {df_clean.shape[1]-1} of {df.shape[1]-1} raw sensors")

df_clean["label"].value_counts().plot(kind="bar", title="Pass (-1) vs Fail (1)")
plt.savefig("class_balance.png", dpi=150, bbox_inches="tight")
plt.close()

fail = df_clean[df_clean.label == 1]
passed = df_clean[df_clean.label == -1]

results = []
for col in df_clean.columns.drop("label"):
    a, b = fail[col].dropna(), passed[col].dropna()
    if len(a) > 5 and len(b) > 5:
        t_stat, p_val = stats.ttest_ind(a, b, equal_var=False, nan_policy="omit")
        results.append((col, p_val))

sig = pd.DataFrame(results, columns=["sensor", "p_value"]).sort_values("p_value")
print(sig.head(20))
sig.to_csv("significant_sensors.csv", index=False)

top_features = sig.head(40)["sensor"].tolist()
X_top = df_clean[top_features]

imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X_top)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

y = df_clean["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, stratify=y, random_state=42
)

logreg = LogisticRegression(class_weight="balanced", max_iter=1000)
logreg.fit(X_train, y_train)
print("Logistic Regression")
print(classification_report(y_test, logreg.predict(X_test)))

rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)
rf.fit(X_train, y_train)
print("Random Forest -- default threshold (0.5)")
print(classification_report(y_test, rf.predict(X_test)))
print("ROC-AUC:", roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1]))

y_scores = rf.predict_proba(X_test)[:, 1]
precisions, recalls, thresholds = precision_recall_curve(y_test, y_scores, pos_label=1)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
best_idx = f1_scores[:-1].argmax()
best_threshold = thresholds[best_idx]
print(f"Best threshold: {best_threshold:.3f} (default was 0.5)")

y_pred_tuned = np.where(y_scores >= best_threshold, 1, -1)
print("Random Forest -- tuned threshold")
print(classification_report(y_test, y_pred_tuned))

iso = IsolationForest(contamination=0.07, random_state=42)
iso.fit(X_scaled)
anomaly_flags = iso.predict(X_scaled)

comparison = pd.DataFrame({"actual": y.values, "anomaly_flag": anomaly_flags})
print(pd.crosstab(comparison.actual, comparison.anomaly_flag))
