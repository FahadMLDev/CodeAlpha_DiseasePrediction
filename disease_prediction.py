"""
CodeAlpha Task 4: Disease Prediction from Medical Data
Default dataset: Breast Cancer Wisconsin (built into scikit-learn, no download needed).
Optional: Pima Diabetes or Heart Disease CSV (see SETTINGS below).
Models: SVM, Logistic Regression, Random Forest, XGBoost
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_val_score, GridSearchCV)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve,
                             confusion_matrix, classification_report)
from xgboost import XGBClassifier

# ---------- SETTINGS ----------
DATASET = "breast_cancer"      # "breast_cancer", or "csv" for diabetes/heart
CSV_PATH = "diabetes.csv"      # used only when DATASET = "csv"
TARGET = "Outcome"             # diabetes: "Outcome" | heart: "target"
SEED = 42

# ---------- Step 1: Load data ----------
if DATASET == "breast_cancer":
    data = load_breast_cancer(as_frame=True)
    X = data.data
    y = 1 - data.target            # flip so 1 = malignant (the disease)
    LABELS = ["Benign", "Malignant"]
else:
    df = pd.read_csv(CSV_PATH)
    y = df[TARGET]
    X = df.drop(columns=[TARGET])
    LABELS = ["No disease", "Disease"]
    # Pima diabetes uses 0 as a hidden "missing" value in these columns
    for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        if col in X.columns:
            X[col] = X[col].replace(0, np.nan)

print("Shape:", X.shape)
print("Class balance:\n", y.value_counts(normalize=True).round(3))
print("Missing values:", int(X.isnull().sum().sum()))

# ---------- Step 2: Split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

# ---------- Step 3: Models (imputer + scaler inside each pipeline) ----------
def pipe(clf):
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()), ("clf", clf)])

models = {
    "SVM": pipe(SVC(probability=True, class_weight="balanced", random_state=SEED)),
    "Logistic Regression": pipe(LogisticRegression(max_iter=2000,
                                class_weight="balanced")),
    "Random Forest": pipe(RandomForestClassifier(n_estimators=300,
                          class_weight="balanced", random_state=SEED)),
    "XGBoost": pipe(XGBClassifier(n_estimators=300, max_depth=3,
                    learning_rate=0.05, eval_metric="logloss", random_state=SEED)),
}

# ---------- Step 4: Cross-validation (more reliable than one split) ----------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
print("\n5-fold cross-validation (ROC-AUC):")
for name, m in models.items():
    s = cross_val_score(m, X_train, y_train, cv=cv, scoring="roc_auc")
    print(f"  {name:20s} {s.mean():.3f} +/- {s.std():.3f}")

# ---------- Step 5: Train and evaluate on the test set ----------
results, probas, preds = [], {}, {}
for name, m in models.items():
    m.fit(X_train, y_train)
    p = m.predict(X_test)
    pr = m.predict_proba(X_test)[:, 1]
    preds[name], probas[name] = p, pr
    results.append({"Model": name,
                    "Accuracy": accuracy_score(y_test, p),
                    "Precision": precision_score(y_test, p),
                    "Recall": recall_score(y_test, p),
                    "F1": f1_score(y_test, p),
                    "ROC-AUC": roc_auc_score(y_test, pr)})
res = pd.DataFrame(results).set_index("Model").round(3)
print("\nTest-set comparison:\n", res)

# ---------- Step 6: Tune the best model (Random Forest) ----------
grid = GridSearchCV(
    models["Random Forest"],
    {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 5, 10],
     "clf__min_samples_leaf": [1, 3]},
    cv=cv, scoring="recall", n_jobs=-1)
grid.fit(X_train, y_train)
tuned = grid.best_estimator_
tp = tuned.predict(X_test)
print("\nBest Random Forest params:", grid.best_params_)
print(f"Tuned RF -> Accuracy {accuracy_score(y_test, tp):.3f}, "
      f"Recall {recall_score(y_test, tp):.3f}, "
      f"ROC-AUC {roc_auc_score(y_test, tuned.predict_proba(X_test)[:, 1]):.3f}")

# ---------- Step 7: Report for the best model by recall, then ROC-AUC ----------
best = res.sort_values(["Recall", "ROC-AUC"], ascending=False).index[0]
print(f"\nBest model (recall first, then ROC-AUC): {best}")
print(classification_report(y_test, preds[best], target_names=LABELS))

# ---------- Step 8: Plots ----------
cm = confusion_matrix(y_test, preds[best])
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=LABELS, yticklabels=LABELS)
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Confusion Matrix: {best}")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150); plt.close()

plt.figure(figsize=(6, 5))
for name, pr in probas.items():
    fpr, tpr, _ = roc_curve(y_test, pr)
    plt.plot(fpr, tpr, label=f"{name} (AUC={res.loc[name, 'ROC-AUC']})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curves"); plt.legend(); plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150); plt.close()

rf = models["Random Forest"].named_steps["clf"]
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values().tail(15)
plt.figure(figsize=(7, 6)); imp.plot(kind="barh")
plt.title("Top 15 Features (Random Forest)"); plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150); plt.close()
print("\nSaved: confusion_matrix.png, roc_curves.png, feature_importance.png")
