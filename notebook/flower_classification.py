import os, time, joblib
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
from sklearn.preprocessing import label_binarize

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ── Load dataset (images -> flattened features) ──────────────────────────────
print("Loading data...")
datagen = ImageDataGenerator(rescale=1./255)
train_data = datagen.flow_from_directory(
    "../data/flowers",
    target_size=(32, 32),       # smaller images → 3072 features (was 12288)
    batch_size=5000,
    class_mode="sparse",
    shuffle=False
)

class_names = list(train_data.class_indices.keys())
num_classes = len(class_names)
print(f"Classes ({num_classes}): {class_names}")

X, y = next(train_data)
X = X.reshape(X.shape[0], -1)      # flatten → (N, 3072)
print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} raw features")

# ── Train / test split ───────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ── Scale ─────────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ── PCA for dimensionality reduction ─────────────────────────────────────────
print("Applying PCA (keeping 95% variance)...")
pca = PCA(n_components=0.95, random_state=42)
X_train = pca.fit_transform(X_train)
X_test  = pca.transform(X_test)
print(f"Reduced to {X_train.shape[1]} PCA components")

# Save preprocessing pipeline
joblib.dump(scaler, "../model/scaler.pkl")
joblib.dump(pca, "../model/pca.pkl")

# ── Models ────────────────────────────────────────────────────────────────────
models = {
    "XGBoost": xgb.XGBClassifier(
        tree_method="hist",
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        n_jobs=-1,
        eval_metric="mlogloss",
        verbosity=0,
    ),
    "LightGBM": lgb.LGBMClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        n_jobs=-1,
        verbose=-1,
    ),
    "CatBoost": CatBoostClassifier(
        iterations=150,
        depth=5,
        learning_rate=0.1,
        thread_count=-1,
        verbose=0,
    ),
}

# ── Train & evaluate ─────────────────────────────────────────────────────────
results = []

for name, model in models.items():
    print(f"\nTraining {name}...")
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    print(f"  Done in {train_time:.2f}s")

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average="weighted")
    auc = roc_auc_score(
        label_binarize(y_test, classes=list(range(num_classes))),
        y_prob,
        average="macro",
        multi_class="ovr",
    )

    print(f"  Accuracy: {acc:.4f}  |  F1: {f1:.4f}  |  ROC-AUC: {auc:.4f}")
    results.append([name, round(acc, 4), round(f1, 4), round(auc, 4), round(train_time, 2)])

    joblib.dump(model, f"../model/{name.lower()}_model.pkl")

# ── Results table ─────────────────────────────────────────────────────────────
df_results = pd.DataFrame(results, columns=["Model", "Accuracy", "F1", "ROC-AUC", "Train Time"])
df_results.to_csv("../model/results_summary.csv", index=False)
print("\n" + df_results.to_string(index=False))

# ── ROC Curves ────────────────────────────────────────────────────────────────
plt.figure(figsize=(8, 6))
for name, model in models.items():
    y_prob = model.predict_proba(X_test)
    fpr, tpr, _ = roc_curve(
        label_binarize(y_test, classes=list(range(num_classes))).ravel(),
        y_prob.ravel(),
    )
    plt.plot(fpr, tpr, label=name)

plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — Flower Classification (Boosting Models)")
plt.legend()
plt.tight_layout()
plt.savefig("../model/roc_curves.png", dpi=150)
plt.close()
print("\nROC curve saved -> model/roc_curves.png")

# ── Confusion Matrices ───────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, model) in zip(axes, models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(f"{name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.suptitle("Confusion Matrices", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("../model/confusion_matrices.png", dpi=150)
plt.close()
print("Confusion matrices saved -> model/confusion_matrices.png")

# ── Quick Prediction Demo ────────────────────────────────────────────────────
print("\n-- Prediction Demo --")
sample_idx = 0
sample = X_test[sample_idx].reshape(1, -1)
true_label = class_names[int(y_test[sample_idx])]

for name, model in models.items():
    pred = np.asarray(model.predict(sample)).flatten()[0]
    pred_class = class_names[int(pred)]
    probs = model.predict_proba(sample)[0]
    confidence = max(probs) * 100
    print(f"  {name:>10}: predicted={pred_class:>12}  (conf={confidence:.1f}%)  actual={true_label}")

print("\nDone! All artifacts saved to model/")
