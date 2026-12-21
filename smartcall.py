"""Shared model code for the SmartCall website (Python)."""
import os
import joblib
import pandas as pd

CALL_COST, DEPOSIT_PROFIT = 50, 500
CUTOFF = CALL_COST / DEPOSIT_PROFIT   # 0.10: call only if the call is worth it
HOT = 0.30
FACTORS = {"poutcome": "result of the past campaign", "contact": "type of contact",
           "month": "month of the call", "euribor3m": "interest rate level",
           "job": "job", "age": "age", "campaign": "number of calls in this campaign"}

HERE = os.path.dirname(os.path.abspath(__file__))
_bundle = None

def bundle():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(os.path.join(HERE, "model.joblib"))
    return _bundle

def level_of(p):
    return "HOT" if p >= HOT else "WARM" if p >= CUTOFF else "SKIP"

def score(df):
    """Return probability, priority and main reasons for every customer row."""
    b = bundle()
    df = df.copy()
    for col in b["columns"]:
        if col not in df:
            df[col] = b["usual"][col]
        elif col in b["numeric"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(b["usual"][col])
    df = df[b["columns"]]
    base = b["model"].predict_proba(df)[:, 1]
    gains = {}
    for col, label in FACTORS.items():
        typical = df.copy()
        typical[col] = b["usual"][col]
        gains[label] = base - b["model"].predict_proba(typical)[:, 1]
    gains = pd.DataFrame(gains)
    reasons = [", ".join(g[g > 0.01].nlargest(2).index) or "no strong positive factor"
               for _, g in gains.iterrows()]
    return pd.DataFrame({"probability": base,
                         "priority": [level_of(p) for p in base],
                         "reasons": reasons}, index=df.index)
