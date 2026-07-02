"""
Model evaluation utilities for ML-IDS.

Provides functions for computing classification metrics, plotting
confusion matrices and ROC curves, SHAP explanations, cross-validation,
and multi-model comparison.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import matplotlib

matplotlib.use("Agg")  # headless backend — must be set before pyplot import

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import label_binarize

from .config import CV_FOLDS, MODELS_DIR, SHAP_SAMPLE_SIZE

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
#  Core evaluation
# ═══════════════════════════════════════════════════════════════════════
def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str = "",
) -> Dict[str, Any]:
    """Evaluate a trained model on a held-out test set.

    Parameters
    ----------
    model : object
        Any model exposing a ``predict(X)`` method.
    X_test : array-like of shape (n_samples, n_features)
    y_test : array-like of shape (n_samples,)
    model_name : str, optional
        Human-readable name used in log messages.

    Returns
    -------
    dict
        Keys: ``accuracy``, ``precision``, ``recall``, ``f1``,
        ``classification_report``, ``confusion_matrix``.
    """
    try:
        y_pred = model.predict(X_test)

        # For autoencoder models that return reconstruction error,
        # the output may need to be converted via classify()
        if hasattr(model, "classify") and y_pred.dtype == np.float64:
            y_pred = model.classify(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        report = classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        )
        cm = confusion_matrix(y_test, y_pred)

        results = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "classification_report": report,
            "confusion_matrix": cm,
            "y_pred": y_pred,
        }

        prefix = f"[{model_name}] " if model_name else ""
        logger.info(
            "%sAccuracy=%.4f  Precision=%.4f  Recall=%.4f  F1=%.4f",
            prefix,
            acc,
            prec,
            rec,
            f1,
        )
        return results

    except Exception:
        logger.exception("Error evaluating model %s", model_name)
        raise


# ═══════════════════════════════════════════════════════════════════════
#  Confusion matrix
# ═══════════════════════════════════════════════════════════════════════
def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
    model_name: str,
    save_path: Optional[str] = None,
) -> None:
    """Plot and save a seaborn confusion-matrix heatmap.

    Parameters
    ----------
    y_true : array-like
    y_pred : array-like
    labels : list of str
        Class labels for the axes.
    model_name : str
    save_path : str or Path, optional
        Defaults to ``<MODELS_DIR>/<model_name>_confusion_matrix.png``.
    """
    try:
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
        )
        ax.set_title(f"Confusion Matrix — {model_name}", fontsize=14)
        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("Actual", fontsize=12)
        plt.tight_layout()

        if save_path is None:
            save_path = MODELS_DIR / f"{model_name}_confusion_matrix.png"
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        logger.info("Confusion matrix saved to %s", save_path)
    except Exception:
        logger.exception("Error plotting confusion matrix for %s", model_name)


# ═══════════════════════════════════════════════════════════════════════
#  ROC curves
# ═══════════════════════════════════════════════════════════════════════
def plot_roc_curves(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    labels: List[str],
    model_name: str,
    save_path: Optional[str] = None,
) -> None:
    """Plot per-class ROC curves with micro/macro AUC.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels (integer-encoded).
    y_proba : array-like of shape (n_samples, n_classes)
        Predicted probabilities.
    labels : list of str
        Class label names.
    model_name : str
    save_path : str or Path, optional
        Defaults to ``<MODELS_DIR>/<model_name>_roc_curves.png``.
    """
    try:
        n_classes = len(labels)
        y_bin = label_binarize(y_true, classes=list(range(n_classes)))

        # Handle binary case where label_binarize returns shape (n, 1)
        if y_bin.shape[1] == 1:
            y_bin = np.hstack([1 - y_bin, y_bin])

        fig, ax = plt.subplots(figsize=(10, 8))

        # Per-class ROC
        fpr_dict, tpr_dict, roc_auc_dict = {}, {}, {}
        for i in range(n_classes):
            fpr_dict[i], tpr_dict[i], _ = roc_curve(y_bin[:, i], y_proba[:, i])
            roc_auc_dict[i] = auc(fpr_dict[i], tpr_dict[i])
            ax.plot(
                fpr_dict[i],
                tpr_dict[i],
                label=f"{labels[i]} (AUC = {roc_auc_dict[i]:.3f})",
            )

        # Macro-average ROC
        all_fpr = np.unique(np.concatenate([fpr_dict[i] for i in range(n_classes)]))
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(n_classes):
            mean_tpr += np.interp(all_fpr, fpr_dict[i], tpr_dict[i])
        mean_tpr /= n_classes
        macro_auc = auc(all_fpr, mean_tpr)
        ax.plot(
            all_fpr,
            mean_tpr,
            label=f"Macro-avg (AUC = {macro_auc:.3f})",
            linestyle="--",
            linewidth=2,
            color="black",
        )

        ax.plot([0, 1], [0, 1], "k:", alpha=0.3)
        ax.set_title(f"ROC Curves — {model_name}", fontsize=14)
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.legend(loc="lower right", fontsize=9)
        plt.tight_layout()

        if save_path is None:
            save_path = MODELS_DIR / f"{model_name}_roc_curves.png"
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        logger.info("ROC curves saved to %s", save_path)
    except Exception:
        logger.exception("Error plotting ROC curves for %s", model_name)


# ═══════════════════════════════════════════════════════════════════════
#  SHAP explanations
# ═══════════════════════════════════════════════════════════════════════
def explain_with_shap(
    model,
    X: np.ndarray,
    feature_names: List[str],
    model_name: str,
    save_path: Optional[str] = None,
) -> Optional[np.ndarray]:
    """Generate a SHAP summary plot for a tree-based model.

    Samples ``SHAP_SAMPLE_SIZE`` rows (default 500) to keep compute
    tractable.

    Parameters
    ----------
    model : object
        A tree-based model (RF, XGBoost, LightGBM).  Must expose the
        underlying sklearn/xgb/lgb estimator.
    X : array-like of shape (n_samples, n_features)
    feature_names : list of str
    model_name : str
    save_path : str or Path, optional
        Defaults to ``<MODELS_DIR>/<model_name>_shap_summary.png``.

    Returns
    -------
    np.ndarray or None
        SHAP values array, or *None* on failure.
    """
    try:
        import shap

        n = min(SHAP_SAMPLE_SIZE, X.shape[0])
        idx = np.random.choice(X.shape[0], n, replace=False)
        X_sample = X[idx] if isinstance(X, np.ndarray) else X.iloc[idx]

        # Get the underlying estimator if wrapped
        estimator = getattr(model, "model", model)

        explainer = shap.TreeExplainer(estimator)
        shap_values = explainer.shap_values(X_sample)

        fig = plt.figure()
        shap.summary_plot(
            shap_values,
            X_sample,
            feature_names=feature_names,
            show=False,
        )
        plt.title(f"SHAP Summary — {model_name}", fontsize=14)
        plt.tight_layout()

        if save_path is None:
            save_path = MODELS_DIR / f"{model_name}_shap_summary.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close("all")
        logger.info("SHAP summary plot saved to %s", save_path)
        return shap_values

    except Exception:
        logger.exception(
            "SHAP explanation failed for %s (may not support this model type)",
            model_name,
        )
        return None


# ═══════════════════════════════════════════════════════════════════════
#  Model comparison
# ═══════════════════════════════════════════════════════════════════════
def compare_models(results_dict: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Create a comparison table across multiple models.

    Parameters
    ----------
    results_dict : dict
        ``{model_name: evaluation_results_dict}``

    Returns
    -------
    pd.DataFrame
        Comparison table indexed by model name.
    """
    rows = []
    for name, res in results_dict.items():
        rows.append(
            {
                "Model": name,
                "Accuracy": res.get("accuracy", 0),
                "Precision": res.get("precision", 0),
                "Recall": res.get("recall", 0),
                "F1 (macro)": res.get("f1", 0),
            }
        )

    df = pd.DataFrame(rows).set_index("Model").sort_values("F1 (macro)", ascending=False)

    logger.info("\n=== Model Comparison ===\n%s", df.to_string())
    print("\n" + "=" * 60)
    print("  MODEL COMPARISON")
    print("=" * 60)
    print(df.to_string())
    print("=" * 60 + "\n")
    return df


# ═══════════════════════════════════════════════════════════════════════
#  Cross-validation
# ═══════════════════════════════════════════════════════════════════════
def cross_validate_model(
    model,
    X: np.ndarray,
    y: np.ndarray,
    cv: Optional[int] = None,
) -> Dict[str, float]:
    """Stratified K-Fold cross-validation.

    Parameters
    ----------
    model : object
        A scikit-learn–compatible estimator (exposes ``.model`` or is one).
    X : array-like of shape (n_samples, n_features)
    y : array-like of shape (n_samples,)
    cv : int, optional
        Number of folds.  Defaults to ``config.CV_FOLDS``.

    Returns
    -------
    dict
        Keys: ``accuracy_mean``, ``accuracy_std``, ``precision_mean``,
        ``precision_std``, ``recall_mean``, ``recall_std``,
        ``f1_mean``, ``f1_std``.
    """
    if cv is None:
        cv = CV_FOLDS

    try:
        # Use the underlying sklearn estimator when available
        estimator = getattr(model, "model", model)

        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

        scoring = {
            "accuracy": "accuracy",
            "precision": "precision_macro",
            "recall": "recall_macro",
            "f1": "f1_macro",
        }

        logger.info("Running %d-fold stratified cross-validation …", cv)
        cv_results = cross_validate(
            estimator, X, y, cv=skf, scoring=scoring, n_jobs=-1
        )

        results = {}
        for metric in ["accuracy", "precision", "recall", "f1"]:
            key = f"test_{metric}"
            results[f"{metric}_mean"] = float(np.mean(cv_results[key]))
            results[f"{metric}_std"] = float(np.std(cv_results[key]))

        logger.info(
            "CV results — Accuracy: %.4f±%.4f  F1: %.4f±%.4f",
            results["accuracy_mean"],
            results["accuracy_std"],
            results["f1_mean"],
            results["f1_std"],
        )
        return results

    except Exception:
        logger.exception("Error during cross-validation")
        raise
