# SmartCall: Term Deposit Campaign Predictor (Language: Python)
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

CALL_COST, DEPOSIT_PROFIT = 50, 500          # assumed values in rupees
CUTOFF = CALL_COST / DEPOSIT_PROFIT          # call only if it is worth it
FACTORS = {"poutcome": "past campaign result", "contact": "contact type",
           "month": "month of call", "euribor3m": "interest rate",
           "job": "job", "age": "age", "campaign": "number of calls"}

def train():
    data = pd.read_csv("data/bank.csv", sep=";")
    y = (data.pop("y") == "yes").astype(int)
    X = data.drop(columns="duration")        # unknown before the call is made
    words = list(X.select_dtypes(exclude="number").columns)
    numbers = list(X.select_dtypes("number").columns)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    models = {"Logistic Regression": LogisticRegression(max_iter=2000),
              "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=1),
              "Random Forest": RandomForestClassifier(
                  200, min_samples_leaf=20, random_state=1),
              "Gradient Boosting": GradientBoostingClassifier(random_state=1)}
    scores, pipes = {}, {}
    for name, model in models.items():
        prep = make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore"), words),
            (StandardScaler(), numbers))
        pipes[name] = make_pipeline(prep, model)
        scores[name] = cross_val_score(
            pipes[name], X_tr, y_tr, cv=5, scoring="roc_auc").mean()
    best = max(scores, key=scores.get)
    model = pipes[best].fit(X_tr, y_tr)
    usual = {c: X_tr[c].mode()[0] if c in words else X_tr[c].median() for c in X}
    return model, usual, scores, best, X_te, y_te

def predict(model, usual, customer):
    row = {**usual, **customer}
    rows = [row] + [{**row, f: usual[f]} for f in FACTORS]
    p = model.predict_proba(pd.DataFrame(rows))[:, 1]
    gains = sorted(zip(p[0] - p[1:], FACTORS.values()), reverse=True)
    reasons = [text for gain, text in gains[:2] if gain > 0.01]
    level = "HOT" if p[0] >= 0.30 else "WARM" if p[0] >= CUTOFF else "SKIP"
    return p[0], level, ", ".join(reasons) or "no strong positive factor"

if __name__ == "__main__":
    model, usual, scores, best, X_te, y_te = train()
    print("===== SMARTCALL : TERM DEPOSIT CAMPAIGN PREDICTOR =====")
    print("Model comparison (5-fold cross validation, ROC-AUC)")
    for name, score in scores.items():
        print(f"  {name:22s}{score:.3f}")
    prob = model.predict_proba(X_te)[:, 1]
    call = prob >= CUTOFF
    tn, fp, fn, tp = confusion_matrix(y_te, call).ravel()
    print(f"\nBest model : {best}")
    print(f"Test ROC-AUC : {roc_auc_score(y_te, prob):.3f}")
    print(f"Accuracy : {(tp + tn) / len(y_te):.1%}")
    print(f"Confusion matrix : TN={tn} FP={fp} FN={fn} TP={tp}")
    print(f"Customers to call : {call.sum()} of {len(y_te)}")
    print(f"Subscribers reached : {tp / (tp + fn):.1%}")
    print(f"Profit, call everyone : Rs {y_te.sum()*DEPOSIT_PROFIT - len(y_te)*CALL_COST:,}")
    print(f"Profit, SmartCall     : Rs {tp*DEPOSIT_PROFIT - call.sum()*CALL_COST:,}")
    print("\nTop 5 customers in the priority call list")
    for i in prob.argsort()[::-1][:5]:
        chance, level, why = predict(model, usual, X_te.iloc[i].to_dict())
        print(f"  ID {X_te.index[i]:<6}{chance:6.1%}  {level}  ({why})")
