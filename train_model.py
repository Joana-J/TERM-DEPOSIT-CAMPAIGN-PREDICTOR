"""Run once:  python train_model.py   (creates model.joblib, metrics.json and a sample file)"""
import json
import joblib
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from smartcall import CALL_COST, CUTOFF, DEPOSIT_PROFIT

# Cross-validation scores measured by main.py of the mini project report
CV_SCORES = {"Logistic Regression": 0.789, "Decision Tree": 0.777,
             "Random Forest": 0.795, "Gradient Boosting": 0.796}

data = pd.read_csv("data/bank.csv", sep=";")
y = (data.pop("y") == "yes").astype(int)
X = data.drop(columns="duration")            # unknown before the call
words = list(X.select_dtypes(exclude="number").columns)
numbers = list(X.select_dtypes("number").columns)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
model = make_pipeline(make_column_transformer(
    (OneHotEncoder(handle_unknown="ignore"), words), (StandardScaler(), numbers)),
    GradientBoostingClassifier(random_state=1)).fit(X_tr, y_tr)
usual = {c: X_tr[c].mode()[0] if c in words else float(X_tr[c].median()) for c in X}
prob = model.predict_proba(X_te)[:, 1]
call = prob >= CUTOFF
tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_te, call).ravel())
metrics = {"cv_scores": CV_SCORES, "best": "Gradient Boosting",
           "test_auc": round(roc_auc_score(y_te, prob), 3),
           "accuracy": round((tp + tn) / len(y_te), 3), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
           "total": int(len(y_te)), "called": int(call.sum()), "subscribers": int(y_te.sum()),
           "profit_all": int(y_te.sum() * DEPOSIT_PROFIT - len(y_te) * CALL_COST),
           "profit_smart": int(tp * DEPOSIT_PROFIT - call.sum() * CALL_COST),
           "records": int(len(X))}
joblib.dump({"model": model, "usual": usual, "columns": list(X.columns),
             "numeric": numbers}, "model.joblib", compress=3)
json.dump(metrics, open("metrics.json", "w"), indent=1)
X_te.sample(40, random_state=3).to_csv("data/sample_customers.csv", index=False)
print(metrics)
