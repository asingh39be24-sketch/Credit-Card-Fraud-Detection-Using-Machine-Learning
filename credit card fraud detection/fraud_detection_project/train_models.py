"""
Credit Card Fraud Detection Using Machine Learning
===================================================
End-to-end training pipeline:

  1. Load the dataset and summarise it
  2. Exploratory data analysis (EDA) figures
  3. Stratified train / validation / test split
  4. Compare 3 models x 4 ways of handling class imbalance (12 combinations)
  5. Tune the best combination with randomized search + cross-validation
  6. Pick a decision threshold from out-of-fold predictions
  7. Evaluate once on the untouched test set
  8. Save the model, figures, metrics and sample transactions for the Flask demo

Usage
-----
    python train_models.py --data creditcard.csv            # full run
    python train_models.py --data creditcard.csv --quick    # fast smoke test (small subset)

Dataset: "Credit Card Fraud Detection", ULB Machine Learning Group (Kaggle: mlg-ulb/creditcardfraud)
Columns: Time, V1..V28 (PCA components), Amount, Class (1 = fraud, 0 = genuine)

The script is split into "# %%" cells, so it can also be opened as a notebook in VS Code / Jupytext.
"""

# %% Imports
import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw to files, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SEED = 42
NAVY, RED, ICE, SLATE, TEAL = "#1E2761", "#E63946", "#CADCFC", "#5B6685", "#1B8A6B"
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"

MODELS = ["Logistic Regression", "Random Forest", "XGBoost"]
STRATEGIES = {
    "none": "No handling (baseline)",
    "class_weight": "Class weighting",
    "smote": "SMOTE",
    "undersample": "Random undersampling",
}

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 200,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": SLATE,
        "axes.labelcolor": NAVY,
        "axes.titleweight": "bold",
        "axes.titlecolor": NAVY,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "axes.grid": True,
        "grid.color": "#E3E7F2",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
    }
)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def to_py(obj):
    """Make numpy types JSON-serialisable."""
    if isinstance(obj, dict):
        return {str(k): to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


# %% 1. Configuration (full run vs quick smoke test)
def get_config(quick):
    if quick:
        return dict(
            sample_rows=60_000, rf_trees=40, xgb_trees=100, search_iter=3, cv_folds=3
        )
    return dict(sample_rows=None, rf_trees=100, xgb_trees=300, search_iter=12, cv_folds=3)


# %% 2. Model + pipeline factory
def make_preprocessor():
    """Scale Time and Amount (the only columns that are not already PCA components).
    RobustScaler uses median / IQR, so the huge Amount outliers do not squash everything else.
    The scaler is *inside* the pipeline, so it is fitted on training data only (no leakage)."""
    return ColumnTransformer(
        [("scale", RobustScaler(), ["Time", "Amount"])],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def make_pipeline(model_name, strategy, cfg, scale_pos_weight=1.0):
    weighted = strategy == "class_weight"

    if model_name == "Logistic Regression":
        clf = LogisticRegression(
            max_iter=1000, class_weight="balanced" if weighted else None, random_state=SEED
        )
    elif model_name == "Random Forest":
        clf = RandomForestClassifier(
            n_estimators=cfg["rf_trees"],
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced_subsample" if weighted else None,
            n_jobs=-1,
            random_state=SEED,
        )
    elif model_name == "XGBoost":
        clf = XGBClassifier(
            n_estimators=cfg["xgb_trees"],
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            eval_metric="aucpr",
            scale_pos_weight=scale_pos_weight if weighted else 1.0,
            n_jobs=-1,
            random_state=SEED,
        )
    else:
        raise ValueError(model_name)

    steps = [("prep", make_preprocessor())]
    # Resampling happens only when the pipeline is *fitted*, never when predicting,
    # and (inside cross-validation) only on the training folds. This avoids leakage.
    if strategy == "smote":
        steps.append(("sampler", SMOTE(random_state=SEED)))
    elif strategy == "undersample":
        steps.append(("sampler", RandomUnderSampler(random_state=SEED)))
    steps.append(("clf", clf))
    return ImbPipeline(steps)


PARAM_SPACES = {
    "Logistic Regression": {"clf__C": [0.01, 0.1, 1, 10, 100]},
    "Random Forest": {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [8, 12, 16],
        "clf__min_samples_leaf": [1, 2, 5],
        "clf__max_features": ["sqrt", 0.3],
    },
    "XGBoost": {
        "clf__n_estimators": [200, 300, 400, 500],
        "clf__max_depth": [3, 4, 5, 6, 8],
        "clf__learning_rate": [0.03, 0.05, 0.1, 0.2],
        "clf__subsample": [0.7, 0.8, 1.0],
        "clf__colsample_bytree": [0.6, 0.8, 1.0],
        "clf__min_child_weight": [1, 3, 5],
        "clf__reg_lambda": [1, 5, 10],
    },
}


# %% 3. Metrics
def evaluate(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# %% 4. EDA figures
def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_eda_figures(df, fig_dir):
    counts = df[TARGET].value_counts().sort_index()

    # Class distribution (log scale so the tiny fraud bar is still visible)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    bars = ax.bar(["Genuine (0)", "Fraud (1)"], counts.values, color=[NAVY, RED], width=0.55)
    ax.set_yscale("log")
    ax.set_ylabel("Number of transactions (log scale)")
    ax.set_title("Class distribution")
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:,}\n({v / len(df):.3%})",
                ha="center", va="bottom", fontsize=10, color=NAVY)
    ax.set_ylim(1, counts.max() * 12)  # start the log axis at 1 so bar heights are not truncated
    ax.grid(axis="x", visible=False)
    save(fig, fig_dir / "class_distribution.png")

    # Amount by class (log scale)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bins = np.logspace(-2, np.log10(max(df["Amount"].max(), 10)), 50)
    for cls, color, label in [(0, NAVY, "Genuine"), (1, RED, "Fraud")]:
        ax.hist(df.loc[df[TARGET] == cls, "Amount"].clip(lower=0.01), bins=bins, density=True,
                alpha=0.6, color=color, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("Transaction amount (log scale)")
    ax.set_ylabel("Density")
    ax.set_title("Transaction amount: fraud vs genuine")
    ax.legend(frameon=False)
    save(fig, fig_dir / "amount_distribution.png")

    # Time by class
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    hours = df["Time"] / 3600
    for cls, color, label in [(0, NAVY, "Genuine"), (1, RED, "Fraud")]:
        ax.hist(hours[df[TARGET] == cls], bins=48, density=True, alpha=0.6, color=color, label=label)
    ax.set_xlabel("Hours since first transaction")
    ax.set_ylabel("Density")
    ax.set_title("Transaction time: fraud vs genuine")
    ax.legend(frameon=False)
    save(fig, fig_dir / "time_distribution.png")

    # Correlation of each feature with the class label
    corr = df[FEATURES + [TARGET]].corr()[TARGET].drop(TARGET)
    top = corr.reindex(corr.abs().sort_values(ascending=False).index)[:15][::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.barh(top.index, top.values, color=[RED if v > 0 else NAVY for v in top.values])
    ax.set_xlabel("Correlation with Class (fraud = 1)")
    ax.set_title("Features most correlated with fraud")
    ax.grid(axis="y", visible=False)
    save(fig, fig_dir / "feature_correlation.png")

    # Distributions of the four most discriminating features
    best4 = list(corr.abs().sort_values(ascending=False).index[:4])
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.6))
    for ax, feat in zip(axes.ravel(), best4):
        lo, hi = df[feat].quantile([0.005, 0.995])
        for cls, color, label in [(0, NAVY, "Genuine"), (1, RED, "Fraud")]:
            ax.hist(df.loc[df[TARGET] == cls, feat].clip(lo, hi), bins=50, density=True,
                    alpha=0.6, color=color, label=label)
        ax.set_title(feat)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Where fraud separates from genuine", color=NAVY, fontweight="bold")
    save(fig, fig_dir / "top_features_by_class.png")
    return best4, corr


# %% 5. Results figures
def plot_strategy_comparison(comp, fig_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    colors = {"Logistic Regression": SLATE, "Random Forest": TEAL, "XGBoost": NAVY}

    ax = axes[0]
    w = 0.26
    x = np.arange(len(STRATEGIES))
    for i, m in enumerate(MODELS):
        vals = [comp[(comp.model == m) & (comp.strategy_key == s)]["pr_auc"].iloc[0] for s in STRATEGIES]
        ax.bar(x + (i - 1) * w, vals, w, label=m, color=colors[m])
    ax.set_xticks(x)
    ax.set_xticklabels([STRATEGIES[s].replace(" (baseline)", "\n(baseline)").replace("Random ", "Random\n") for s in STRATEGIES])
    ax.set_ylabel("PR-AUC (validation set)")
    ax.set_title("PR-AUC by model and imbalance strategy")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=3)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    markers = {"none": "o", "class_weight": "s", "smote": "^", "undersample": "D"}
    for _, r in comp.iterrows():
        ax.scatter(r["recall"], r["precision"], s=90, color=colors[r["model"]],
                   marker=markers[r["strategy_key"]], edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_xlabel("Recall (validation, threshold 0.5)")
    ax.set_ylabel("Precision (validation, threshold 0.5)")
    ax.set_title("Precision vs recall trade-off")
    ax.set_xlim(0, 1.03)
    ax.set_ylim(0, 1.03)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=colors[m], label=m) for m in MODELS]
    handles += [Line2D([], [], marker=markers[k], ls="", color="#444444", label=v.replace(" (baseline)", ""))
                for k, v in STRATEGIES.items()]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower center",
              bbox_to_anchor=(0.5, -0.42), ncol=4, columnspacing=1.0, handletextpad=0.3)
    save(fig, fig_dir / "strategy_comparison.png")


def plot_validation_pr_curves(comp, val_probas, y_val, fig_dir):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    colors = {"Logistic Regression": SLATE, "Random Forest": TEAL, "XGBoost": NAVY}
    for m in MODELS:
        sub = comp[comp.model == m].sort_values("pr_auc", ascending=False).iloc[0]
        p, r, _ = precision_recall_curve(y_val, val_probas[(m, sub.strategy_key)])
        ax.plot(r, p, color=colors[m], lw=2, label=f"{m} + {sub.strategy} (AP {sub.pr_auc:.3f})")
    ax.axhline(y_val.mean(), color=RED, ls="--", lw=1, label=f"No-skill baseline ({y_val.mean():.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves (validation set)")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    save(fig, fig_dir / "pr_curves_validation.png")


def plot_test_curves(y_test, proba, test_at_thr, fig_dir, title_suffix):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    p, r, _ = precision_recall_curve(y_test, proba)
    axes[0].plot(r, p, color=NAVY, lw=2.2, label=f"{title_suffix} (AP = {test_at_thr['pr_auc']:.3f})")
    axes[0].scatter([test_at_thr["recall"]], [test_at_thr["precision"]], color=RED, s=80, zorder=5,
                    label=f"Chosen threshold {test_at_thr['threshold']:.2f}")
    axes[0].axhline(y_test.mean(), color=SLATE, ls="--", lw=1, label="No-skill baseline")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Precision-Recall curve (test set)")
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(frameon=False, loc="lower left")

    fpr, tpr, _ = roc_curve(y_test, proba)
    axes[1].plot(fpr, tpr, color=NAVY, lw=2.2, label=f"ROC-AUC = {test_at_thr['roc_auc']:.4f}")
    axes[1].plot([0, 1], [0, 1], color=SLATE, ls="--", lw=1, label="Random guessing")
    axes[1].set_xlabel("False positive rate")
    axes[1].set_ylabel("True positive rate")
    axes[1].set_title("ROC curve (test set)")
    axes[1].legend(frameon=False, loc="lower right")
    save(fig, fig_dir / "test_curves.png")


def plot_confusion(m, fig_dir):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm, cmap="Blues", norm=matplotlib.colors.LogNorm(vmin=max(cm.min(), 1), vmax=cm.max()))
    ax.grid(False)
    labels = [["True negative", "False positive"], ["False negative", "True positive"]]
    for i in range(2):
        for j in range(2):
            dark = cm[i, j] > cm.max() ** 0.5
            ax.text(j, i, f"{cm[i, j]:,}\n{labels[i][j]}", ha="center", va="center",
                    color="white" if dark else NAVY, fontsize=11, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted genuine", "Predicted fraud"])
    ax.set_yticklabels(["Actually genuine", "Actually fraud"])
    ax.set_title(f"Confusion matrix (test set, threshold {m['threshold']:.2f})")
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, fig_dir / "confusion_matrix.png")


def plot_threshold_tradeoff(y_train, oof, thr, fig_dir):
    p, r, t = precision_recall_curve(y_train, oof)
    f1 = 2 * p * r / (p + r + 1e-12)
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.plot(t, p[:-1], color=NAVY, lw=2, label="Precision")
    ax.plot(t, r[:-1], color=RED, lw=2, label="Recall")
    ax.plot(t, f1[:-1], color=TEAL, lw=2, ls="--", label="F1")
    ax.axvline(thr, color=SLATE, ls=":", lw=1.5)
    ax.text(min(thr + 0.02, 0.8), 0.5, f"chosen threshold = {thr:.2f}", color=SLATE, fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", pad=2))
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score (out-of-fold predictions)")
    ax.set_title("Choosing the decision threshold")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=3)
    save(fig, fig_dir / "threshold_tradeoff.png")


def plot_importance(imp, fig_dir):
    top = imp[:15][::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.barh([n for n, _ in top], [v for _, v in top], color=NAVY)
    ax.set_xlabel("Importance")
    ax.set_title("Top 15 features of the final model")
    ax.grid(axis="y", visible=False)
    save(fig, fig_dir / "feature_importance.png")


# %% 6. Main
def main():
    ap = argparse.ArgumentParser(description="Train credit card fraud detection models")
    ap.add_argument("--data", required=True, help="path to creditcard.csv")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent), help="output folder")
    ap.add_argument("--quick", action="store_true", help="fast smoke test on a small subset")
    args = ap.parse_args()

    cfg = get_config(args.quick)
    out = Path(args.out)
    fig_dir, model_dir, res_dir = out / "figures", out / "models", out / "results"
    for d in (fig_dir, model_dir, res_dir):
        d.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # ---- Load + summarise ------------------------------------------------
    log(f"Loading {args.data}")
    df = pd.read_csv(args.data)
    missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"Dataset is missing columns: {missing_cols}")
    if cfg["sample_rows"] and len(df) > cfg["sample_rows"]:
        log(f"QUICK MODE: using a stratified subset of {cfg['sample_rows']:,} rows")
        df, _ = train_test_split(df, train_size=cfg["sample_rows"], stratify=df[TARGET], random_state=SEED)
    df = df.reset_index(drop=True)

    summary = {
        "rows": len(df),
        "columns": df.shape[1],
        "fraud": int(df[TARGET].sum()),
        "genuine": int((df[TARGET] == 0).sum()),
        "fraud_pct": float(df[TARGET].mean() * 100),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "time_span_hours": float(df["Time"].max() / 3600),
        "amount_mean": float(df["Amount"].mean()),
        "amount_median": float(df["Amount"].median()),
        "amount_max": float(df["Amount"].max()),
        "amount_mean_fraud": float(df.loc[df[TARGET] == 1, "Amount"].mean()),
        "amount_mean_genuine": float(df.loc[df[TARGET] == 0, "Amount"].mean()),
        "amount_median_fraud": float(df.loc[df[TARGET] == 1, "Amount"].median()),
        "amount_median_genuine": float(df.loc[df[TARGET] == 0, "Amount"].median()),
        "quick_mode": bool(args.quick),
    }
    log(f"Rows {summary['rows']:,} | fraud {summary['fraud']:,} ({summary['fraud_pct']:.3f}%) | "
        f"missing {summary['missing_values']} | duplicates {summary['duplicate_rows']}")

    # ---- EDA ---------------------------------------------------------------
    log("EDA figures")
    top4, corr = make_eda_figures(df, fig_dir)
    summary["top_correlated_features"] = {k: float(corr[k]) for k in corr.abs().sort_values(ascending=False).index[:10]}

    # ---- Split: train / validation / test ---------------------------------
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_sub, X_val, y_sub, y_val = train_test_split(X_train, y_train, test_size=0.25, stratify=y_train, random_state=SEED)
    splits = {
        "train": [len(X_train), int(y_train.sum())],
        "train_fit": [len(X_sub), int(y_sub.sum())],
        "validation": [len(X_val), int(y_val.sum())],
        "test": [len(X_test), int(y_test.sum())],
    }
    log(f"Split sizes (rows, frauds): {splits}")
    spw = float((y_sub == 0).sum() / max((y_sub == 1).sum(), 1))  # for XGBoost class weighting

    # ---- Compare 3 models x 4 strategies ----------------------------------
    log("Comparing 12 model + imbalance-strategy combinations on the validation set")
    rows, val_probas = [], {}
    for model_name in MODELS:
        for key, strat_name in STRATEGIES.items():
            t0 = time.time()
            pipe = make_pipeline(model_name, key, cfg, scale_pos_weight=spw)
            pipe.fit(X_sub, y_sub)
            proba = pipe.predict_proba(X_val)[:, 1]
            val_probas[(model_name, key)] = proba
            m = evaluate(y_val, proba, 0.5)
            m.update(model=model_name, strategy=strat_name, strategy_key=key, fit_seconds=time.time() - t0)
            rows.append(m)
            log(f"  {model_name:<20} {strat_name:<24} PR-AUC {m['pr_auc']:.4f}  "
                f"P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}  ({m['fit_seconds']:.0f}s)")
    comp = pd.DataFrame(rows)
    comp.to_csv(res_dir / "model_comparison.csv", index=False)
    plot_strategy_comparison(comp, fig_dir)
    plot_validation_pr_curves(comp, val_probas, y_val, fig_dir)

    best = comp.sort_values("pr_auc", ascending=False).iloc[0]
    log(f"Best on validation PR-AUC: {best.model} + {best.strategy} ({best.pr_auc:.4f})")

    # ---- Tune the winner ---------------------------------------------------
    log(f"Tuning {best.model} + {best.strategy} (randomized search, {cfg['search_iter']} candidates x "
        f"{cfg['cv_folds']}-fold CV, scoring = PR-AUC)")
    spw_full = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    base = make_pipeline(best.model, best.strategy_key, cfg, scale_pos_weight=spw_full)
    space = PARAM_SPACES[best.model]
    n_combos = int(np.prod([len(v) for v in space.values()]))
    cv = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(
        base, space, n_iter=min(cfg["search_iter"], n_combos), scoring="average_precision",
        cv=cv, random_state=SEED, n_jobs=1, refit=True, verbose=0,
    )
    t0 = time.time()
    search.fit(X_train, y_train)
    tune_seconds = time.time() - t0
    log(f"Best CV PR-AUC {search.best_score_:.4f} with {search.best_params_} ({tune_seconds:.0f}s)")
    final = search.best_estimator_

    # ---- Choose decision threshold from out-of-fold predictions -----------
    log("Choosing decision threshold from out-of-fold predictions on the training data")
    oof = cross_val_predict(clone(final), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    p, r, t = precision_recall_curve(y_train, oof)
    f1 = 2 * p * r / (p + r + 1e-12)
    threshold = float(t[int(np.argmax(f1[:-1]))])
    log(f"Chosen threshold = {threshold:.3f} (maximises F1 on out-of-fold predictions)")
    plot_threshold_tradeoff(y_train, oof, threshold, fig_dir)

    # ---- Final evaluation on the untouched test set ------------------------
    log("Final evaluation on the held-out test set")
    test_proba = final.predict_proba(X_test)[:, 1]
    test_at_thr = evaluate(y_test, test_proba, threshold)
    test_at_half = evaluate(y_test, test_proba, 0.5)
    dummy = evaluate(y_test, np.zeros(len(y_test)), 0.5)  # "always predict genuine"
    final_label = f"{best.model} + {best.strategy}"
    plot_test_curves(y_test, test_proba, test_at_thr, fig_dir, final_label)
    plot_confusion(test_at_thr, fig_dir)
    log(f"TEST  precision {test_at_thr['precision']:.4f}  recall {test_at_thr['recall']:.4f}  "
        f"F1 {test_at_thr['f1']:.4f}  PR-AUC {test_at_thr['pr_auc']:.4f}  ROC-AUC {test_at_thr['roc_auc']:.4f}")
    log(f"Dummy 'always genuine' accuracy on test: {dummy['accuracy']:.4%}")

    # ---- Feature importance ------------------------------------------------
    names = list(final.named_steps["prep"].get_feature_names_out())
    clf = final.named_steps["clf"]
    values = clf.feature_importances_ if hasattr(clf, "feature_importances_") else np.abs(clf.coef_[0])
    importance = sorted(zip(names, [float(v) for v in values]), key=lambda kv: kv[1], reverse=True)
    plot_importance(importance, fig_dir)

    # ---- Save artefacts ----------------------------------------------------
    joblib.dump({"pipeline": final, "threshold": threshold, "features": FEATURES}, model_dir / "fraud_model.joblib")

    rng = np.random.RandomState(SEED)
    sample_rows = {}
    for label, cls in [("genuine", 0), ("fraud", 1)]:
        pool = X_test[y_test == cls]
        pick = pool.iloc[rng.choice(len(pool), size=min(25, len(pool)), replace=False)]
        sample_rows[label] = pick.round(6).to_dict(orient="records")
    (model_dir / "samples.json").write_text(json.dumps(sample_rows))

    results = {
        "dataset": summary,
        "splits": splits,
        "comparison": comp.drop(columns=["strategy_key"]).to_dict(orient="records"),
        "best_combination": {"model": best.model, "strategy": best.strategy,
                             "validation_pr_auc": float(best.pr_auc)},
        "tuning": {"search_iterations": min(cfg["search_iter"], n_combos), "cv_folds": cfg["cv_folds"],
                   "scoring": "average_precision", "best_cv_pr_auc": float(search.best_score_),
                   "best_params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()},
                   "seconds": tune_seconds},
        "threshold": threshold,
        "test_at_threshold": test_at_thr,
        "test_at_0.5": test_at_half,
        "dummy_always_genuine_test": dummy,
        "feature_importance_top": importance[:15],
        "top_features_by_class": top4,
        "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "seed": SEED,
        "total_runtime_seconds": time.time() - t_start,
    }
    (res_dir / "results.json").write_text(json.dumps(to_py(results), indent=2))
    log(f"Done in {(time.time() - t_start) / 60:.1f} min. Model saved to {model_dir / 'fraud_model.joblib'}")


if __name__ == "__main__":
    main()
