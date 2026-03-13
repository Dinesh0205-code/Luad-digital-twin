import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import os

def train_survival_models(data_path, models_dir):
    print("Starting Digital Twin for Lung Cancer Treatment Pipeline")
    print("-" * 60)
    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)

    # ── 1.  Target column ──────────────────────────────────────────────────────
    # 'survival_status' is a raw string: 'Dead' | 'Alive' | 'Unknown'
    target_raw = 'survival_status'
    if target_raw not in df.columns:
        raise KeyError(f"Column '{target_raw}' not found. Re-run preprocessing first.")

    # Binary label: Dead=1, Alive=0  (drop Unknowns for clean training)
    df_clean = df[df[target_raw].isin(['Dead', 'Alive'])].copy()
    df_clean['target'] = (df_clean[target_raw] == 'Dead').astype(int)

    print(f"Samples after removing 'Unknown' status: {len(df_clean)}")
    print(f"  Alive: {(df_clean['target']==0).sum()}  |  Dead: {(df_clean['target']==1).sum()}")
    print()

    # ── 2.  Feature matrix ─────────────────────────────────────────────────────
    # Drop ID, raw label, and the binary target
    drop_cols = ['cases.submitter_id', target_raw, 'target']
    X = df_clean.drop(columns=[c for c in drop_cols if c in df_clean.columns])
    y = df_clean['target']

    # Save feature names so app.py always uses the same columns
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(list(X.columns), os.path.join(models_dir, "feature_names.pkl"))

    # ── 3.  Train / Test split ─────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train size: {len(X_train)}   Test size: {len(X_test)}")
    print()

    # ── 4.  Models ─────────────────────────────────────────────────────────────
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "XGBoost":             XGBClassifier(n_estimators=200, eval_metric='logloss',
                                             random_state=42, verbosity=0)
    }

    results = []
    trained_models = {}

    print("Training models...")
    for name, model in models.items():
        print(f"  - Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)
        auc  = roc_auc_score(y_test, y_prob)

        results.append({"Model": name, "Accuracy": acc, "Precision": prec,
                         "Recall": rec, "F1-Score": f1, "ROC-AUC": auc})
        trained_models[name] = model

    # ── 5.  Print comparison ───────────────────────────────────────────────────
    results_df = pd.DataFrame(results).sort_values("F1-Score", ascending=False)
    print()
    print("Model Comparison Table:")
    print("-" * 72)
    header = "{:<25} {:>10} {:>10} {:>8} {:>10} {:>10}".format(
        "Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC")
    print(header)
    print("-" * 72)
    for _, row in results_df.iterrows():
        print("{:<25} {:>10.4f} {:>10.4f} {:>8.4f} {:>10.4f} {:>10.4f}".format(
            row["Model"], row["Accuracy"], row["Precision"],
            row["Recall"], row["F1-Score"], row["ROC-AUC"]))
    print("-" * 72)

    # ── 6.  Save best model ────────────────────────────────────────────────────
    best_name  = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]
    best_path  = os.path.join(models_dir, "best_model.pkl")
    joblib.dump(best_model, best_path)
    print(f"\nBest model: {best_name}")
    print(f"  Accuracy  : {results_df.iloc[0]['Accuracy']:.4f}  ({results_df.iloc[0]['Accuracy']*100:.2f}%)")
    print(f"  F1-Score  : {results_df.iloc[0]['F1-Score']:.4f}")
    print(f"  ROC-AUC   : {results_df.iloc[0]['ROC-AUC']:.4f}")
    print(f"Saved to {best_path}")

    # ── 7.  Feature importance (Random Forest) ─────────────────────────────────
    rf = trained_models["Random Forest"]
    importances = rf.feature_importances_
    top_n = 20
    indices = np.argsort(importances)[-top_n:]

    plt.figure(figsize=(10, 8))
    plt.title(f"Top {top_n} Feature Importances (Random Forest)")
    plt.barh(range(top_n), importances[indices], align='center', color='steelblue')
    plt.yticks(range(top_n), [X.columns[i] for i in indices], fontsize=9)
    plt.xlabel("Relative Importance")
    plt.tight_layout()
    plot_path = "outputs/feature_importance.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Feature importance plot saved to {plot_path}")

    return results_df

if __name__ == "__main__":
    train_survival_models("outputs/patient_vectors.csv", "models")
