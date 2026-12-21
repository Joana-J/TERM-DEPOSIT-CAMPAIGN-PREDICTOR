"""SmartCall website (Flask).  Run locally:  python app.py"""
import io
import os
import json
import pandas as pd
from flask import Flask, Response, render_template, request
from smartcall import CALL_COST, CUTOFF, DEPOSIT_PROFIT, HOT, score

HERE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
METRICS = json.load(open(os.path.join(HERE, "metrics.json")))
CHOICES = {
    "job": "admin. blue-collar technician services management retired student self-employed unemployed housemaid entrepreneur".split(),
    "marital": ["married", "single", "divorced"],
    "education": ["university.degree", "high.school", "professional.course", "basic.9y", "basic.6y", "basic.4y"],
    "housing": ["yes", "no"], "loan": ["no", "yes"], "contact": ["cellular", "telephone"],
    "month": "mar apr may jun jul aug sep oct nov dec".split(),
    "poutcome": ["nonexistent", "failure", "success"]}
LABELS = {"job": "Job", "marital": "Marital status", "education": "Education",
          "housing": "Housing loan", "loan": "Personal loan", "contact": "Contact type",
          "month": "Month of call", "poutcome": "Result of past campaign"}
NUMBERS = {"age": ("Age", 35), "campaign": ("Calls in this campaign", 1),
           "previous": ("Earlier contacts", 0)}
COMMON = dict(cutoff=CUTOFF, hot=HOT, cost=CALL_COST, profit=DEPOSIT_PROFIT)

@app.route("/", methods=["GET", "POST"])
def predict():
    form = {k: v[1] for k, v in NUMBERS.items()}
    form.update({k: o[0] for k, o in CHOICES.items()})
    result = None
    if request.method == "POST":
        form.update(request.form.to_dict())
        try:
            row = {k: int(form[k]) if k in NUMBERS else form[k] for k in {**NUMBERS, **CHOICES}}
            row["pdays"] = 6 if row["previous"] > 0 else 999
            result = score(pd.DataFrame([row])).iloc[0].to_dict()
        except (ValueError, KeyError):
            result = {"error": "Enter whole numbers for age, calls and earlier contacts."}
    return render_template("predict.html", page="predict", form=form, result=result,
                           choices=CHOICES, labels=LABELS, numbers=NUMBERS, **COMMON)

@app.route("/call-list", methods=["GET", "POST"])
def call_list():
    rows, error, stats = None, None, None
    if request.method == "POST":
        file = request.files.get("file")
        try:
            if not file or not file.filename:
                raise ValueError("Choose a CSV file first.")
            data = pd.read_csv(file, sep=None, engine="python")
            if len(data) > 2000:
                raise ValueError("Upload at most 2,000 customers at a time.")
            if "age" not in data or "job" not in data:
                raise ValueError("The file needs at least the columns 'age' and 'job'.")
            data.columns = [c.strip().strip('"') for c in data.columns]
            result = score(data)
            out = pd.concat([data.reset_index(drop=True), result.reset_index(drop=True)], axis=1)
            out = out.sort_values("probability", ascending=False).reset_index(drop=True)
            if request.form.get("action") == "download":
                out["probability"] = out["probability"].round(4)
                return Response(out.to_csv(index=False), mimetype="text/csv", headers={
                    "Content-Disposition": "attachment; filename=smartcall_call_list.csv"})
            stats = {k: int((out.priority == k).sum()) for k in ("HOT", "WARM", "SKIP")}
            stats["total"] = len(out)
            rows = out[["age", "job", "contact", "month", "poutcome",
                        "probability", "priority", "reasons"]].head(100).to_dict("records") \
                if all(c in out for c in ("contact", "month", "poutcome")) else \
                out[["age", "job", "probability", "priority", "reasons"]].head(100).to_dict("records")
        except Exception as exc:
            error = str(exc) if isinstance(exc, ValueError) else \
                "This file could not be read. Use a CSV like the sample file."
    return render_template("calllist.html", page="call", rows=rows, error=error,
                           stats=stats, **COMMON)

@app.route("/models")
def models():
    return render_template("models.html", page="models", m=METRICS, **COMMON)

@app.route("/about")
def about():
    return render_template("about.html", page="about", m=METRICS, **COMMON)

@app.route("/sample.csv")
def sample():
    return Response(open(os.path.join(HERE, "data", "sample_customers.csv")).read(), mimetype="text/csv", headers={
        "Content-Disposition": "attachment; filename=sample_customers.csv"})

if __name__ == "__main__":
    app.run(debug=True)
