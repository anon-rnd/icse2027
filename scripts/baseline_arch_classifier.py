import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None


warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
)


METRIC_FEATURES = [
    "num_nodes",
    "num_edges",
    "num_cyclic_components",
    "avg_fan_in",
    "avg_fan_out",
]

DIFF_FEATURES = [
    "diff_chars",
    "diff_lines",
    "added_lines",
    "removed_lines",
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def metric_vector(metrics: dict) -> np.ndarray:
    return np.array([metrics.get(k, 0.0) for k in METRIC_FEATURES], dtype=float)


def diff_vector(diff_stats: dict) -> np.ndarray:
    return np.array([diff_stats.get(k, 0.0) for k in DIFF_FEATURES], dtype=float)


def before_metrics_path(dataset_dir: Path, sample: dict) -> Path:
    return dataset_dir / sample["graph_before"].replace(
        "graphs", "metrics"
    ).replace("_graph.json", "_metrics.json")


def codebert_path(dataset_dir: Path, sample: dict) -> Path:
    old_path = Path(sample["commit_embedding"])
    filename = old_path.name.replace("_commit_embedding.json", "_codebert.npy")
    return dataset_dir / "codebert_embeddings" / filename


def make_label(delta, edge_threshold, node_threshold, cyclic_threshold) -> int:
    d = dict(zip(METRIC_FEATURES, delta))
    return int(
        abs(d["num_edges"]) >= edge_threshold
        or abs(d["num_nodes"]) >= node_threshold
        or abs(d["num_cyclic_components"]) >= cyclic_threshold
    )


def load_samples(dataset_dir, edge_threshold, node_threshold, cyclic_threshold, use_codebert):
    X_metrics = []
    X_diff = []
    X_codebert = []
    X_diff_codebert = []
    y = []

    skipped_codebert = 0

    with (dataset_dir / "samples.jsonl").open(encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)

            before = metric_vector(load_json(before_metrics_path(dataset_dir, sample)))
            after = metric_vector(load_json(dataset_dir / sample["target_metrics"]))
            diff = diff_vector(load_json(dataset_dir / sample["commit_embedding"]))
            delta = after - before

            label = make_label(delta, edge_threshold, node_threshold, cyclic_threshold)

            X_metrics.append(before)
            X_diff.append(np.concatenate([before, diff]))
            y.append(label)

            if use_codebert:
                cb_path = codebert_path(dataset_dir, sample)
                if cb_path.exists():
                    codebert = np.load(cb_path).astype(float)
                    X_codebert.append(np.concatenate([before, codebert]))
                    X_diff_codebert.append(np.concatenate([before, diff, codebert]))
                else:
                    skipped_codebert += 1
                    X_metrics.pop()
                    X_diff.pop()
                    y.pop()

    if use_codebert and skipped_codebert:
        print(f"Skipped samples with missing CodeBERT embeddings: {skipped_codebert}")

    X_metrics = np.vstack(X_metrics)
    X_diff = np.vstack(X_diff)
    y = np.array(y)

    if use_codebert:
        X_codebert = np.vstack(X_codebert)
        X_diff_codebert = np.vstack(X_diff_codebert)
    else:
        X_codebert = None
        X_diff_codebert = None

    return X_metrics, X_diff, X_codebert, X_diff_codebert, y


def chronological_split(X, y, train_ratio=0.7, val_ratio=0.15):
    n = len(y)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    return (
        X[:train_end], y[:train_end],
        X[train_end:val_end], y[train_end:val_end],
        X[val_end:], y[val_end:],
    )


def pca_codebert_features(
    X_train,
    X_val,
    X_test,
    pca_components,
    pca_variance,
    num_non_codebert_features,
):
    base_train = X_train[:, :num_non_codebert_features]
    codebert_train = X_train[:, num_non_codebert_features:]

    base_val = X_val[:, :num_non_codebert_features]
    codebert_val = X_val[:, num_non_codebert_features:]

    base_test = X_test[:, :num_non_codebert_features]
    codebert_test = X_test[:, num_non_codebert_features:]

    scaler = StandardScaler()
    codebert_train_scaled = scaler.fit_transform(codebert_train)
    codebert_val_scaled = scaler.transform(codebert_val)
    codebert_test_scaled = scaler.transform(codebert_test)

    max_components = min(codebert_train.shape[0], codebert_train.shape[1])

    if pca_variance is not None:
        if not (0.0 < pca_variance <= 1.0):
            raise ValueError("--pca-variance must be in the interval (0, 1].")

        pca_full = PCA(n_components=max_components, random_state=42)
        pca_full.fit(codebert_train_scaled)

        cumulative = np.cumsum(pca_full.explained_variance_ratio_)
        actual_components = int(np.searchsorted(cumulative, pca_variance) + 1)
        actual_components = min(actual_components, max_components)
        pca_selection = "variance"
        pca_requested = float(pca_variance)
    else:
        actual_components = min(pca_components, max_components)
        pca_selection = "fixed_components"
        pca_requested = int(pca_components)

    pca = PCA(n_components=actual_components, random_state=42)
    codebert_train_pca = pca.fit_transform(codebert_train_scaled)
    codebert_val_pca = pca.transform(codebert_val_scaled)
    codebert_test_pca = pca.transform(codebert_test_scaled)

    explained_variance = float(pca.explained_variance_ratio_.sum())

    pca_metadata = {
        "selection": pca_selection,
        "requested": pca_requested,
        "components_actual": int(actual_components),
        "explained_variance": explained_variance,
        "max_components": int(max_components),
        "num_non_codebert_features": int(num_non_codebert_features),
        "codebert_embedding_dim": int(codebert_train.shape[1]),
    }

    return (
        np.hstack([base_train, codebert_train_pca]),
        np.hstack([base_val, codebert_val_pca]),
        np.hstack([base_test, codebert_test_pca]),
        pca_metadata,
    )


def get_positive_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]

    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X), dtype=float)
        if scores.max() == scores.min():
            return np.zeros_like(scores)
        return (scores - scores.min()) / (scores.max() - scores.min())

    return None


def predict_from_threshold(y_score, threshold):
    return (y_score >= threshold).astype(int)


def find_best_threshold(y_true, y_score, metric="f1", num_thresholds=101):
    thresholds = np.linspace(0.0, 1.0, num_thresholds)

    best_threshold = 0.5
    best_score = -1.0

    for threshold in thresholds:
        y_pred = predict_from_threshold(y_score, threshold)

        if metric == "f1":
            score = f1_score(y_true, y_pred, zero_division=0)
        elif metric == "balanced_accuracy":
            score = balanced_accuracy_score(y_true, y_pred)
        else:
            raise ValueError(f"Unsupported threshold metric: {metric}")

        if score > best_score:
            best_score = score
            best_threshold = float(threshold)

    return best_threshold, float(best_score)


def compute_metrics_from_predictions(y_test, y_pred, y_score=None):
    result = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": None,
        "pr_auc": None,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    if y_score is not None:
        try:
            result["roc_auc"] = float(roc_auc_score(y_test, y_score))
        except ValueError:
            result["roc_auc"] = None

        try:
            result["pr_auc"] = float(average_precision_score(y_test, y_score))
        except ValueError:
            result["pr_auc"] = None

    return result


def print_metrics(result):
    print(f"Accuracy:          {result['accuracy']:.6f}")
    print(f"Balanced accuracy: {result['balanced_accuracy']:.6f}")
    print(f"Precision:         {result['precision']:.6f}")
    print(f"Recall:            {result['recall']:.6f}")
    print(f"F1:                {result['f1']:.6f}")

    print(f"ROC-AUC:           {result['roc_auc']:.6f}" if result["roc_auc"] is not None else "ROC-AUC:           undefined")
    print(f"PR-AUC:            {result['pr_auc']:.6f}" if result["pr_auc"] is not None else "PR-AUC:            undefined")

    print("Confusion matrix:")
    print(np.array(result["confusion_matrix"]))


def evaluate_model(name, model, X_val, y_val, X_test, y_test, threshold_metric, num_thresholds):
    print(f"\n=== {name} ===")

    y_score_val = get_positive_scores(model, X_val)
    y_score_test = get_positive_scores(model, X_test)

    if y_score_test is None:
        y_pred_default = model.predict(X_test)
        default_result = compute_metrics_from_predictions(y_test, y_pred_default)
        tuned_result = None
        threshold = None
        validation_score = None
    else:
        y_pred_default = predict_from_threshold(y_score_test, 0.5)
        default_result = compute_metrics_from_predictions(y_test, y_pred_default, y_score_test)

        threshold, validation_score = find_best_threshold(
            y_true=y_val,
            y_score=y_score_val,
            metric=threshold_metric,
            num_thresholds=num_thresholds,
        )

        y_pred_tuned = predict_from_threshold(y_score_test, threshold)
        tuned_result = compute_metrics_from_predictions(y_test, y_pred_tuned, y_score_test)

    print("\n--- Default threshold 0.50 ---")
    print_metrics(default_result)

    if tuned_result is not None:
        print(f"\n--- Tuned threshold {threshold:.3f} (validation {threshold_metric}={validation_score:.6f}) ---")
        print_metrics(tuned_result)
        print(classification_report(y_test, predict_from_threshold(y_score_test, threshold), zero_division=0))
    else:
        print("\n--- Tuned threshold unavailable ---")
        print(classification_report(y_test, y_pred_default, zero_division=0))

    return {
        "model": name,
        "default_threshold": 0.5,
        "default_threshold_results": default_result,
        "tuned_threshold": threshold,
        "threshold_selection_metric": threshold_metric,
        "validation_threshold_score": validation_score,
        "tuned_threshold_results": tuned_result,
    }


class MajorityClassifier:
    def fit(self, X, y):
        counts = np.bincount(y)
        self.majority_class = int(np.argmax(counts))
        return self

    def predict(self, X):
        return np.full(len(X), self.majority_class, dtype=int)

    def predict_proba(self, X):
        proba = np.zeros((len(X), 2))
        proba[:, self.majority_class] = 1.0
        return proba


def class_balance_summary(y_train):
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))

    scale_pos_weight = None
    if n_pos > 0:
        scale_pos_weight = n_neg / n_pos

    return {
        "train_negatives": n_neg,
        "train_positives": n_pos,
        "scale_pos_weight": scale_pos_weight,
    }


def fit_random_forest(X_train, y_train, balance_classes):
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced" if balance_classes else None,
        min_samples_leaf=2,
    )
    model.fit(X_train, y_train)
    return model


def fit_xgboost(X_train, y_train, balance_classes):
    if XGBClassifier is None:
        return None

    params = {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "logloss",
        "random_state": 42,
        "n_jobs": -1,
    }

    if balance_classes:
        summary = class_balance_summary(y_train)
        if summary["scale_pos_weight"] is not None:
            params["scale_pos_weight"] = summary["scale_pos_weight"]

    model = XGBClassifier(**params)
    model.fit(X_train, y_train)
    return model


def fit_lightgbm(X_train, y_train, balance_classes):
    if LGBMClassifier is None:
        return None

    model = LGBMClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
        class_weight="balanced" if balance_classes else None,
    )
    model.fit(X_train, y_train)
    return model


def append_model_result(results, name, model, X_val, y_val, X_test, y_test, threshold_metric, num_thresholds, skipped_reason=None):
    if model is None:
        print(f"\n=== {name}: skipped ===")
        print(skipped_reason or "Model unavailable.")
        results.append({
            "model": name,
            "skipped": True,
            "reason": skipped_reason or "model unavailable",
        })
        return

    results.append(
        evaluate_model(
            name=name,
            model=model,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            threshold_metric=threshold_metric,
            num_thresholds=num_thresholds,
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--edge-threshold", type=int, default=10)
    parser.add_argument("--node-threshold", type=int, default=2)
    parser.add_argument("--cyclic-threshold", type=int, default=1)
    parser.add_argument("--pca-components", type=int, default=50)
    parser.add_argument(
        "--pca-variance",
        type=float,
        default=None,
        help=(
            "Select the smallest number of PCA components that retains this "
            "fraction of training-set CodeBERT variance, e.g. 0.90. "
            "Overrides --pca-components when set."
        ),
    )
    parser.add_argument(
        "--balance-classes",
        action="store_true",
        help="Use class-balanced training weights for supported classifiers.",
    )
    parser.add_argument(
        "--threshold-metric",
        choices=["f1", "balanced_accuracy"],
        default="f1",
    )
    parser.add_argument("--num-thresholds", type=int, default=101)
    parser.add_argument("--no-codebert", action="store_true")
    parser.add_argument("--json-out", default=None)

    args = parser.parse_args()

    if args.pca_variance is not None and not (0.0 < args.pca_variance <= 1.0):
        raise ValueError("--pca-variance must be in the interval (0, 1].")

    dataset_dir = Path(args.dataset)
    use_codebert = not args.no_codebert

    X_metrics, X_diff, X_codebert, X_diff_codebert, y = load_samples(
        dataset_dir,
        edge_threshold=args.edge_threshold,
        node_threshold=args.node_threshold,
        cyclic_threshold=args.cyclic_threshold,
        use_codebert=use_codebert,
    )

    X_train_m, y_train, X_val_m, y_val, X_test_m, y_test = chronological_split(X_metrics, y)
    X_train_d, _, X_val_d, _, X_test_d, _ = chronological_split(X_diff, y)

    balance_summary = class_balance_summary(y_train)

    print(f"Dataset: {dataset_dir}")
    print(f"Samples: {len(y)}")
    print(f"Positive class ratio: {y.mean():.4f}")
    print(f"Train: {len(y_train)}")
    print(f"Validation: {len(y_val)}")
    print(f"Test: {len(y_test)}")
    print(f"Class balancing: {'enabled' if args.balance_classes else 'disabled'}")
    print(f"Train positives: {balance_summary['train_positives']}")
    print(f"Train negatives: {balance_summary['train_negatives']}")
    print(f"scale_pos_weight: {balance_summary['scale_pos_weight']}")
    print(
        f"Label: |Δedges| >= {args.edge_threshold} OR "
        f"|Δnodes| >= {args.node_threshold} OR "
        f"|Δcyclic_components| >= {args.cyclic_threshold}"
    )
    print(f"Threshold tuning: metric={args.threshold_metric}, num_thresholds={args.num_thresholds}")

    results = {
        "dataset": str(dataset_dir),
        "task": "architectural_impact_classification",
        "label_definition": {
            "edge_threshold": args.edge_threshold,
            "node_threshold": args.node_threshold,
            "cyclic_threshold": args.cyclic_threshold,
        },
        "class_balancing": {
            "enabled": args.balance_classes,
            "strategy": "balanced class_weight for sklearn/LightGBM, scale_pos_weight for XGBoost",
            **balance_summary,
        },
        "threshold_tuning": {
            "enabled": True,
            "selection_split": "validation",
            "selection_metric": args.threshold_metric,
            "num_thresholds": args.num_thresholds,
        },
        "features": {
            "metric_features": METRIC_FEATURES,
            "diff_features": DIFF_FEATURES,
            "codebert_enabled": use_codebert,
            "codebert_pca_selection": (
                "variance" if use_codebert and args.pca_variance is not None
                else "fixed_components" if use_codebert
                else None
            ),
            "codebert_pca_components_requested": (
                args.pca_components
                if use_codebert and args.pca_variance is None
                else None
            ),
            "codebert_pca_variance_requested": (
                args.pca_variance
                if use_codebert and args.pca_variance is not None
                else None
            ),
            "feature_configurations": [
                "metrics_t",
                "metrics_t + diff_stats",
                "metrics_t + PCA(CodeBERT)",
                "metrics_t + diff_stats + PCA(CodeBERT)",
            ] if use_codebert else [
                "metrics_t",
                "metrics_t + diff_stats",
            ],
        },
        "split": {
            "samples": int(len(y)),
            "train": int(len(y_train)),
            "validation": int(len(y_val)),
            "test": int(len(y_test)),
            "positive_class_ratio_all": float(y.mean()),
            "positive_class_ratio_train": float(y_train.mean()),
            "positive_class_ratio_validation": float(y_val.mean()),
            "positive_class_ratio_test": float(y_test.mean()),
        },
        "results": [],
    }

    if use_codebert:
        X_train_c, _, X_val_c, _, X_test_c, _ = chronological_split(X_codebert, y)
        X_train_dc, _, X_val_dc, _, X_test_dc, _ = chronological_split(X_diff_codebert, y)

        (
            X_train_codebert_pca,
            X_val_codebert_pca,
            X_test_codebert_pca,
            pca_metrics_codebert,
        ) = pca_codebert_features(
            X_train_c,
            X_val_c,
            X_test_c,
            args.pca_components,
            args.pca_variance,
            len(METRIC_FEATURES),
        )

        (
            X_train_diff_codebert_pca,
            X_val_diff_codebert_pca,
            X_test_diff_codebert_pca,
            pca_metrics_diff_codebert,
        ) = pca_codebert_features(
            X_train_dc,
            X_val_dc,
            X_test_dc,
            args.pca_components,
            args.pca_variance,
            len(METRIC_FEATURES) + len(DIFF_FEATURES),
        )

        results["features"]["codebert_pca_metrics_codebert"] = pca_metrics_codebert
        results["features"]["codebert_pca_metrics_diff_codebert"] = pca_metrics_diff_codebert

        pca_label = (
            f"var={args.pca_variance:.2f}"
            if args.pca_variance is not None
            else f"{args.pca_components}"
        )
    else:
        X_train_codebert_pca = X_val_codebert_pca = X_test_codebert_pca = None
        X_train_diff_codebert_pca = X_val_diff_codebert_pca = X_test_diff_codebert_pca = None
        print("CodeBERT: disabled via --no-codebert")

    majority = MajorityClassifier().fit(X_train_m, y_train)
    append_model_result(
        results["results"],
        "Majority baseline",
        majority,
        X_val_m,
        y_val,
        X_test_m,
        y_test,
        args.threshold_metric,
        args.num_thresholds,
    )

    logistic_metrics = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced" if args.balance_classes else None,
        )),
    ])
    logistic_metrics.fit(X_train_m, y_train)
    append_model_result(
        results["results"],
        "Logistic Regression: metrics_t",
        logistic_metrics,
        X_val_m,
        y_val,
        X_test_m,
        y_test,
        args.threshold_metric,
        args.num_thresholds,
    )

    append_model_result(
        results["results"],
        "Random Forest: metrics_t + diff_stats",
        fit_random_forest(X_train_d, y_train, args.balance_classes),
        X_val_d,
        y_val,
        X_test_d,
        y_test,
        args.threshold_metric,
        args.num_thresholds,
    )

    if use_codebert:
        append_model_result(
            results["results"],
            f"Random Forest: metrics_t + PCA(CodeBERT, {pca_label})",
            fit_random_forest(X_train_codebert_pca, y_train, args.balance_classes),
            X_val_codebert_pca,
            y_val,
            X_test_codebert_pca,
            y_test,
            args.threshold_metric,
            args.num_thresholds,
        )

        append_model_result(
            results["results"],
            f"Random Forest: metrics_t + diff_stats + PCA(CodeBERT, {pca_label})",
            fit_random_forest(X_train_diff_codebert_pca, y_train, args.balance_classes),
            X_val_diff_codebert_pca,
            y_val,
            X_test_diff_codebert_pca,
            y_test,
            args.threshold_metric,
            args.num_thresholds,
        )

    append_model_result(
        results["results"],
        "XGBoost: metrics_t + diff_stats",
        fit_xgboost(X_train_d, y_train, args.balance_classes),
        X_val_d,
        y_val,
        X_test_d,
        y_test,
        args.threshold_metric,
        args.num_thresholds,
        skipped_reason="xgboost not installed" if XGBClassifier is None else None,
    )

    if use_codebert:
        append_model_result(
            results["results"],
            f"XGBoost: metrics_t + PCA(CodeBERT, {pca_label})",
            fit_xgboost(X_train_codebert_pca, y_train, args.balance_classes),
            X_val_codebert_pca,
            y_val,
            X_test_codebert_pca,
            y_test,
            args.threshold_metric,
            args.num_thresholds,
            skipped_reason="xgboost not installed" if XGBClassifier is None else None,
        )

        append_model_result(
            results["results"],
            f"XGBoost: metrics_t + diff_stats + PCA(CodeBERT, {pca_label})",
            fit_xgboost(X_train_diff_codebert_pca, y_train, args.balance_classes),
            X_val_diff_codebert_pca,
            y_val,
            X_test_diff_codebert_pca,
            y_test,
            args.threshold_metric,
            args.num_thresholds,
            skipped_reason="xgboost not installed" if XGBClassifier is None else None,
        )

    append_model_result(
        results["results"],
        "LightGBM: metrics_t + diff_stats",
        fit_lightgbm(X_train_d, y_train, args.balance_classes),
        X_val_d,
        y_val,
        X_test_d,
        y_test,
        args.threshold_metric,
        args.num_thresholds,
        skipped_reason="lightgbm not installed" if LGBMClassifier is None else None,
    )

    if use_codebert:
        append_model_result(
            results["results"],
            f"LightGBM: metrics_t + PCA(CodeBERT, {pca_label})",
            fit_lightgbm(X_train_codebert_pca, y_train, args.balance_classes),
            X_val_codebert_pca,
            y_val,
            X_test_codebert_pca,
            y_test,
            args.threshold_metric,
            args.num_thresholds,
            skipped_reason="lightgbm not installed" if LGBMClassifier is None else None,
        )

        append_model_result(
            results["results"],
            f"LightGBM: metrics_t + diff_stats + PCA(CodeBERT, {pca_label})",
            fit_lightgbm(X_train_diff_codebert_pca, y_train, args.balance_classes),
            X_val_diff_codebert_pca,
            y_val,
            X_test_diff_codebert_pca,
            y_test,
            args.threshold_metric,
            args.num_thresholds,
            skipped_reason="lightgbm not installed" if LGBMClassifier is None else None,
        )

    if args.json_out:
        json_out = Path(args.json_out)
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nJSON results written to: {json_out}")


if __name__ == "__main__":
    main()