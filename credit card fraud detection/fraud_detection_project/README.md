# Credit Card Fraud Detection Using Machine Learning

Semester 5 Machine Learning project, Thapar Institute of Engineering and Technology, Patiala.
Team: Aryan (1024170240) and Manan Garg (1024170227).

The project trains and compares machine learning models that separate fraudulent credit card
transactions from genuine ones, handles the extreme class imbalance (about 0.17% fraud), and serves
the best model through a small Flask web app.

## What is in this folder

| File / folder | Purpose |
|---|---|
| `train_models.py` | The full pipeline: EDA, preprocessing, 12 model + imbalance-strategy combinations, tuning, threshold selection, final test evaluation, saving everything |
| `app.py`, `templates/index.html` | Flask demo: enter or load a transaction and get a fraud probability |
| `requirements.txt` | Libraries to install (minimum versions) |
| `requirements-tested.txt` | The exact versions used during development |
| `models/` | Created by training: `fraud_model.joblib` (model, scaler and decision threshold) and `samples.json` (example transactions for the demo) |
| `figures/` | Created by training: every chart used in the report and presentation |
| `results/` | Created by training: `results.json` (all metrics) and `model_comparison.csv` |

## Dataset

"Credit Card Fraud Detection", ULB Machine Learning Group, on Kaggle (`mlg-ulb/creditcardfraud`).
284,807 transactions made by European cardholders over two days in September 2013, of which 492 are
fraud. Features `V1` to `V28` are PCA components (anonymised), plus `Time`, `Amount` and the label `Class`.
The file is not included here because of its size (about 150 MB). Download `creditcard.csv` from Kaggle
and place it next to `train_models.py`.

## How to run

```bash
# 1. (optional) create a virtual environment
python -m venv .venv
.venv\Scripts\activate            # Windows      (Mac/Linux: source .venv/bin/activate)

# 2. install the libraries
pip install -r requirements.txt

# 3. train (full run; a quick smoke test is available with --quick)
python train_models.py --data creditcard.csv

# 4. start the demo, then open http://127.0.0.1:5000
python app.py
```

Training prints its progress as it goes and writes the model, figures and metrics into `models/`,
`figures/` and `results/`. Run it again at any time; every random
step uses `random_state = 42`. Results can still differ slightly between computers (third decimal, mostly for
XGBoost), so the numbers in `results/` are the ones from the run that produced the saved model.

## Method in brief

1. **Split.** Stratified 80% train / 20% test. The training part is split again into 75% model-fitting
   and 25% validation, so models are compared on data that is neither the fitting data nor the test data.
2. **Preprocessing.** `Time` and `Amount` are scaled with `RobustScaler` (robust to the very large
   amounts). The scaler lives inside the pipeline, so it only ever learns from training data.
3. **Imbalance handling.** Four options are compared: none (baseline), class weighting, SMOTE
   (synthetic oversampling) and random undersampling. Resampling happens only when fitting, and only on
   training folds, so no synthetic or duplicated rows leak into validation or test data.
4. **Models.** Logistic Regression, Random Forest, XGBoost. That gives 12 combinations, compared on
   validation PR-AUC (area under the precision-recall curve), which is meaningful under heavy imbalance
   where plain accuracy is not.
5. **Tuning.** The best combination is tuned with randomized search and stratified 3-fold
   cross-validation, scored by PR-AUC.
6. **Threshold.** The decision threshold is chosen to maximise F1 on out-of-fold predictions on the
   training data, not on the test set.
7. **Final evaluation.** The tuned model is scored once on the untouched test set.

## Results (full run on the real dataset, seed 42)

| Item | Value |
|---|---|
| Best of the 12 combinations (validation PR-AUC) | XGBoost with class weighting: 0.829 (plain XGBoost: 0.822) |
| Tuning (12 settings, 3-fold CV) | best cross-validated PR-AUC 0.853 |
| Decision threshold (max F1 on out-of-fold training predictions) | 0.611 |
| Test set, threshold 0.611 | precision 0.880, recall 0.827, F1 0.853, PR-AUC 0.874, ROC-AUC 0.979 |
| Test confusion matrix | 56,853 true negatives, 11 false positives, 17 false negatives, 81 true positives |

Class weighting helped XGBoost only marginally (+0.007 PR-AUC) and hurt Logistic Regression and Random Forest;
SMOTE and random undersampling were worse than plain training for all three models. Every number is in
`results/results.json`; the charts are in `figures/`.

## Notes

- `V1` to `V28` are anonymised, so the demo cannot ask for meaningful values by hand. Use
  "Load a genuine example" / "Load a fraud example" (random real rows from the test set), paste a row
  from the CSV, or edit any field and press "Check this transaction".
- The saved model only works with the library versions it was trained with. If you move the project to
  another machine, re-run `train_models.py` there instead of copying `models/`.
