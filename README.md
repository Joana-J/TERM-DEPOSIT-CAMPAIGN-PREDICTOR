# SmartCall: Term Deposit Campaign Predictor

A Python mini project that predicts which bank customers may accept a term deposit offer, using **classification**. It turns the prediction into a practical call list: who to call first, who to skip, and why.

Mini project, Kalaignar Karunanidhi Institute of Technology.

**Live demo:** `https://YOUR-USERNAME.github.io/YOUR-REPO/` (see [Publish the demo](#publish-the-demo))

![Predict page](docs/images/predict.png)

## What it does

- Estimates the probability that a customer will subscribe to a term deposit.
- Compares four classifiers (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting) with 5-fold cross validation and picks the best.
- Leaves out the call `duration` column, because it is only known after the call has ended.
- Uses money to decide: a call costs Rs 50 and a deposit earns Rs 500 (assumed values), so a customer is worth calling when the chance is at least 10%.
- Groups customers as **HOT** (30% or more), **WARM** (10% to under 30%) or **SKIP** (under 10%) and names the main reasons.
- Ranks a whole customer CSV into a call list.

## Results (8,238 unseen customers)

| Measure | Value |
|---|---|
| Test ROC-AUC | 0.809 |
| Customers called | 1,812 of 8,238 |
| Subscribers reached | 625 of 928 (67.3%) |
| Profit, calling everyone | Rs 52,100 |
| Profit, SmartCall | Rs 221,900 |

Accuracy alone is misleading here, because saying "no" to everyone scores about 88.7%.

## Quick start

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO.git
cd YOUR-REPO
pip install -r requirements.txt
```

**Console version** (prints the model comparison, results and a top-5 call list):

```bash
python main.py
```

**Website** (Flask):

```bash
python app.py
```

Then open http://127.0.0.1:5000. If you see a scikit-learn version error, rebuild the model once with `python train_model.py`.

## Project structure

```
main.py             console version (trains, compares, prints results)
app.py              Flask website
smartcall.py        scoring code shared by the website
train_model.py      trains the final model and writes model.joblib
templates/, static/ website pages and styles
data/               Bank Marketing dataset and a 40-customer sample file
docs/index.html     static demo (runs the exported model in the browser)
docs/images/        screenshots
```

## Publish the demo

`docs/index.html` is a single page that runs the trained model in the browser, so it needs no server. On GitHub open **Settings > Pages**, choose **Deploy from a branch**, then **main** and the **/docs** folder.

## Limits

- The data is from one Portuguese bank (2008 to 2010). Retrain with local data before real use.
- The cost and profit values are assumptions for demonstration.
- A probability is an estimate, not a promise.

## Data and references

- Bank Marketing dataset, UCI Machine Learning Repository (CC BY 4.0): https://archive.ics.uci.edu/dataset/222/bank+marketing
- Moro, S., Cortez, P. and Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22-31. https://doi.org/10.1016/j.dss.2014.03.001

## License

MIT. See [LICENSE](LICENSE).
