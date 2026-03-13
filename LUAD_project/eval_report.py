import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

df = pd.read_csv('outputs/patient_vectors.csv')

target_col = 'demographic.vital_status_Dead'
drop_cols = ['cases.submitter_id', target_col]
leakage_cols = [col for col in df.columns if 'vital_status' in col and col != target_col]
drop_cols.extend(leakage_cols)

X = df.drop(columns=drop_cols)
y = df[target_col]

print("Dataset Info:")
print("  Total samples      :", len(df))
print("  Features           :", X.shape[1])
print("  Alive (0)          :", int((y == 0).sum()))
print("  Dead (1)           :", int((y == 1).sum()))
print("  Dead ratio         :", round(y.mean()*100, 2), "%")
print()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("Train size:", len(X_train), "  Test size:", len(X_test))
print()

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost':             XGBClassifier(eval_metric='logloss', random_state=42)
}

header = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
print("{:<25} {:>10} {:>10} {:>10} {:>10} {:>10}".format(*header))
print("-" * 80)

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_prob) if y_prob is not None else float('nan')
    print("{:<25} {:>10.4f} {:>10.4f} {:>10.4f} {:>10.4f} {:>10.4f}".format(name, acc, prec, rec, f1, auc))
    results.append((name, acc, prec, rec, f1, auc))

best = max(results, key=lambda r: r[4])
print()
print("Best model by F1-Score:", best[0])
print("  Accuracy  :", round(best[1]*100, 2), "%")
print("  Precision :", round(best[2]*100, 2), "%")
print("  Recall    :", round(best[3]*100, 2), "%")
print("  F1-Score  :", round(best[4]*100, 2), "%")
print("  ROC-AUC   :", round(best[5]*100, 2), "%")
