#!/usr/bin/env python3

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None


warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
)


INPUT_METRIC_FEATURES = [
    "num_nodes",
    "num_edges",
    "num_cyclic_components",
    "avg_fan_in",
    "avg_fan_out",
]

TARGET_METRIC_FEATURES = [
    "num_nodes",
    "num_edges",
    "num_cyclic_components",
]

DIFF_FEATURES = [
    "diff_chars",
    "diff_lines",
    "added_lines",
    "removed_lines",
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def vector_from_features(values: dict, features: list[str]) -> np.ndarray:
    return np.array([values.get(k, 0.0) for k in features], dtype=float)


def input_metric_vector(metrics: dict) -> np.ndarray:
    return vector_from_features(metrics, INPUT_METRIC_FEATURES)


def target_metric_vector(metrics: dict) -> np.ndarray:
    return vector_from_features(metrics, TARGET_METRIC_FEATURES)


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


def load_samples(dataset_dir: Path, use_codebert: bool):
    X_metrics = []
    X_diff = []
    X_codebert = []
    X_diff_codebert = []
    y_metrics = []
    y_deltas = []

    skipped_codebert = 0
    missing_codebert_examples = []

    samples_path = dataset_dir / "samples.jsonl"
    if not samples_path.exists():
        raise FileNotFoundError(f"Could not find {samples_path}")

    with samples_path.open(encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)

            before_metrics = load_json(before_metrics_path(dataset_dir, sample))
            after_metrics = load_json(dataset_dir / sample["target_metrics"])

            before_input = input_metric_vector(before_metrics)
            before_target = target_metric_vector(before_metrics)
            after_target = target_metric_vector(after_metrics)

            diff = diff_vector(load_json(dataset_dir / sample["commit_embedding"]))
            delta = after_target - before_target

            if use_codebert:
                cb_path = codebert_path(dataset_dir, sample)
                if not cb_path.exists():
                    skipped_codebert += 1
                    if len(missing_codebert_examples) < 20:
                        missing_codebert_examples.append(str(cb_path))
                    continue

                codebert = np.load(cb_path).astype(float)
                X_codebert.append(np.concatenate([before_input, codebert]))
                X_diff_codebert.append(np.concatenate([before_input, diff, codebert]))

            X_metrics.append(before_input)
            X_diff.append(np.concatenate([before_input, diff]))
            y_metrics.append(after_target)
            y_deltas.append(delta)

    if not X_metrics:
        raise RuntimeError(f"No usable samples loaded for {dataset_dir}")

    if use_codebert and skipped_codebert:
        print(f"Skipped samples with missing CodeBERT embeddings: {skipped_codebert}")

    X_metrics = np.vstack(X_metrics)
    X_diff = np.vstack(X_diff)
    y_metrics = np.vstack(y_metrics)
    y_deltas = np.vstack(y_deltas)

    if use_codebert:
        X_codebert = np.vstack(X_codebert)
        X_diff_codebert = np.vstack(X_diff_codebert)
    else:
        X_codebert = None
        X_diff_codebert = None

    metadata = {
        "skipped_codebert": int(skipped_codebert),
        "missing_codebert_examples": missing_codebert_examples,
    }

    return X_metrics, X_diff, X_codebert, X_diff_codebert, y_metrics, y_deltas, metadata


def chronological_split(X, y, train_ratio=0.7, val_ratio=0.15):
    n = len(y)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    return (
        X[:train_end], y[:train_end],
        X[train_end:val_end], y[train_end:val_end],
        X[val_end:], y[val_end:],
    )


def split_all(X_metrics, X_diff, X_codebert, X_diff_codebert, y, use_codebert: bool):
    X_train_m, y_train, X_val_m, y_val, X_test_m, y_test = chronological_split(
        X_metrics, y
    )
    X_train_d, _, X_val_d, _, X_test_d, _ = chronological_split(X_diff, y)

    splits = {
        "metrics": (X_train_m, X_val_m, X_test_m),
        "diff": (X_train_d, X_val_d, X_test_d),
        "y": (y_train, y_val, y_test),
    }

    if use_codebert:
        X_train_c, _, X_val_c, _, X_test_c, _ = chronological_split(X_codebert, y)
        X_train_dc, _, X_val_dc, _, X_test_dc, _ = chronological_split(
            X_diff_codebert, y
        )
        splits["codebert"] = (X_train_c, X_val_c, X_test_c)
        splits["diff_codebert"] = (X_train_dc, X_val_dc, X_test_dc)

    return splits


def pca_codebert_features(
    X_train,
    X_val,
    X_test,
    num_non_codebert_features: int,
    pca_components: int,
    pca_variance: float | None,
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

    max_components = min(
        codebert_train_scaled.shape[0],
        codebert_train_scaled.shape[1],
    )

    if pca_variance is not None:
        if not (0.0 < pca_variance <= 1.0):
            raise ValueError("--pca-variance must be in the range (0, 1].")

        pca_full = PCA(n_components=max_components, random_state=42)
        pca_full.fit(codebert_train_scaled)

        cumulative = np.cumsum(pca_full.explained_variance_ratio_)
        actual_components = int(np.searchsorted(cumulative, pca_variance) + 1)
        actual_components = min(actual_components, max_components)
        pca_mode = "variance"
        requested = float(pca_variance)
    else:
        actual_components = min(pca_components, max_components)
        pca_mode = "fixed_components"
        requested = int(pca_components)

    pca = PCA(n_components=actual_components, random_state=42)
    codebert_train_pca = pca.fit_transform(codebert_train_scaled)
    codebert_val_pca = pca.transform(codebert_val_scaled)
    codebert_test_pca = pca.transform(codebert_test_scaled)

    explained = float(pca.explained_variance_ratio_.sum())

    X_train_final = np.hstack([base_train, codebert_train_pca])
    X_val_final = np.hstack([base_val, codebert_val_pca])
    X_test_final = np.hstack([base_test, codebert_test_pca])

    pca_metadata = {
        "pca_mode": pca_mode,
        "pca_requested": requested,
        "pca_components_actual": int(actual_components),
        "pca_explained_variance": explained,
        "max_components": int(max_components),
        "num_non_codebert_features": int(num_non_codebert_features),
        "codebert_embedding_dim": int(codebert_train.shape[1]),
    }

    return X_train_final, X_val_final, X_test_final, pca_metadata


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, target_names: list[str]):
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))

    per_metric = {}
    for idx, name in enumerate(target_names):
        per_metric[name] = {
            "mae": float(mean_absolute_error(y_true[:, idx], y_pred[:, idx])),
            "mse": float(mean_squared_error(y_true[:, idx], y_pred[:, idx])),
        }

    return {
        "mae": mae,
        "mse": mse,
        "per_metric": per_metric,
    }


def fit_predict_model(model, X_train, y_train, X_test):
    model.fit(X_train, y_train)
    return model.predict(X_test)


def make_random_forest():
    return RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )


def make_xgboost():
    if XGBRegressor is None:
        return None

    return MultiOutputRegressor(
        XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        )
    )


def make_lightgbm():
    if LGBMRegressor is None:
        return None

    return MultiOutputRegressor(
        LGBMRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
    )


def make_linear_regression():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])


def make_ridge():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", Ridge(alpha=1.0, random_state=42)),
    ])


def make_mlp():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", MLPRegressor(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            alpha=1e-4,
            learning_rate_init=1e-3,
            max_iter=500,
            early_stopping=True,
            random_state=42,
        )),
    ])


def append_model_result(
    results: list,
    target_name: str,
    model_name: str,
    feature_config: str,
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    target_columns: list[str],
    pca_metadata: dict | None = None,
    skipped_reason: str | None = None,
):
    if model is None:
        print(f"Skipping {target_name} / {model_name} / {feature_config}: {skipped_reason}")
        results.append({
            "target": target_name,
            "model": model_name,
            "feature_config": feature_config,
            "skipped": True,
            "reason": skipped_reason or "model unavailable",
            "pca": pca_metadata,
        })
        return

    y_pred = fit_predict_model(model, X_train, y_train, X_test)
    metrics = evaluate_predictions(y_test, y_pred, target_columns)

    results.append({
        "target": target_name,
        "model": model_name,
        "feature_config": feature_config,
        **metrics,
        "pca": pca_metadata,
    })


def append_persistence_result(
    results: list,
    target_name: str,
    y_test: np.ndarray,
    X_test_metrics: np.ndarray,
    target_columns: list[str],
):
    if target_name == "metrics":
        # The input architecture vector contains additional context metrics
        # (avg_fan_in and avg_fan_out). The next-state target only contains
        # TARGET_METRIC_FEATURES, which are the first dimensions of the input
        # vector by construction.
        y_pred = X_test_metrics[:, :len(TARGET_METRIC_FEATURES)].copy()
        model_name = "Persistence baseline: predict metrics_t"
        feature_config = "metrics_t"
    elif target_name == "deltas":
        y_pred = np.zeros_like(y_test)
        model_name = "Persistence baseline: predict delta=0"
        feature_config = "constant_zero_delta"
    else:
        raise ValueError(f"Unsupported target for persistence: {target_name}")

    metrics = evaluate_predictions(y_test, y_pred, target_columns)

    results.append({
        "target": target_name,
        "model": model_name,
        "feature_config": feature_config,
        **metrics,
        "pca": None,
    })


def run_regression_for_target(
    target_name: str,
    y: np.ndarray,
    X_metrics: np.ndarray,
    X_diff: np.ndarray,
    X_codebert: np.ndarray | None,
    X_diff_codebert: np.ndarray | None,
    use_codebert: bool,
    pca_components: int,
    pca_variance: float | None,
    include_mlp: bool,
):
    if target_name == "metrics":
        target_columns = TARGET_METRIC_FEATURES
    elif target_name == "deltas":
        target_columns = [f"delta_{name}" for name in TARGET_METRIC_FEATURES]
    else:
        raise ValueError(f"Unsupported target: {target_name}")

    splits = split_all(
        X_metrics=X_metrics,
        X_diff=X_diff,
        X_codebert=X_codebert,
        X_diff_codebert=X_diff_codebert,
        y=y,
        use_codebert=use_codebert,
    )

    X_train_m, X_val_m, X_test_m = splits["metrics"]
    X_train_d, X_val_d, X_test_d = splits["diff"]
    y_train, y_val, y_test = splits["y"]

    results = []

    append_persistence_result(
        results=results,
        target_name=target_name,
        y_test=y_test,
        X_test_metrics=X_test_m,
        target_columns=target_columns,
    )

    append_model_result(
        results,
        target_name,
        "Linear Regression",
        "metrics_t",
        make_linear_regression(),
        X_train_m,
        y_train,
        X_test_m,
        y_test,
        target_columns,
    )

    append_model_result(
        results,
        target_name,
        "Linear Regression",
        "metrics_t + diff_stats",
        make_linear_regression(),
        X_train_d,
        y_train,
        X_test_d,
        y_test,
        target_columns,
    )

    append_model_result(
        results,
        target_name,
        "Random Forest",
        "metrics_t + diff_stats",
        make_random_forest(),
        X_train_d,
        y_train,
        X_test_d,
        y_test,
        target_columns,
    )

    append_model_result(
        results,
        target_name,
        "XGBoost",
        "metrics_t + diff_stats",
        make_xgboost(),
        X_train_d,
        y_train,
        X_test_d,
        y_test,
        target_columns,
        skipped_reason="xgboost not installed" if XGBRegressor is None else None,
    )

    append_model_result(
        results,
        target_name,
        "LightGBM",
        "metrics_t + diff_stats",
        make_lightgbm(),
        X_train_d,
        y_train,
        X_test_d,
        y_test,
        target_columns,
        skipped_reason="lightgbm not installed" if LGBMRegressor is None else None,
    )

    if use_codebert:
        X_train_c, X_val_c, X_test_c = splits["codebert"]
        X_train_dc, X_val_dc, X_test_dc = splits["diff_codebert"]

        (
            X_train_c_pca,
            X_val_c_pca,
            X_test_c_pca,
            pca_c,
        ) = pca_codebert_features(
            X_train_c,
            X_val_c,
            X_test_c,
            num_non_codebert_features=len(INPUT_METRIC_FEATURES),
            pca_components=pca_components,
            pca_variance=pca_variance,
        )

        (
            X_train_dc_pca,
            X_val_dc_pca,
            X_test_dc_pca,
            pca_dc,
        ) = pca_codebert_features(
            X_train_dc,
            X_val_dc,
            X_test_dc,
            num_non_codebert_features=len(INPUT_METRIC_FEATURES) + len(DIFF_FEATURES),
            pca_components=pca_components,
            pca_variance=pca_variance,
        )

        cb_label = (
            f"PCA(CodeBERT, var={pca_variance})"
            if pca_variance is not None
            else f"PCA(CodeBERT, {pca_components})"
        )

        append_model_result(
            results,
            target_name,
            "Ridge Regression",
            f"metrics_t + {cb_label}",
            make_ridge(),
            X_train_c_pca,
            y_train,
            X_test_c_pca,
            y_test,
            target_columns,
            pca_metadata=pca_c,
        )

        append_model_result(
            results,
            target_name,
            "Ridge Regression",
            f"metrics_t + diff_stats + {cb_label}",
            make_ridge(),
            X_train_dc_pca,
            y_train,
            X_test_dc_pca,
            y_test,
            target_columns,
            pca_metadata=pca_dc,
        )

        append_model_result(
            results,
            target_name,
            "Random Forest",
            f"metrics_t + {cb_label}",
            make_random_forest(),
            X_train_c_pca,
            y_train,
            X_test_c_pca,
            y_test,
            target_columns,
            pca_metadata=pca_c,
        )

        append_model_result(
            results,
            target_name,
            "Random Forest",
            f"metrics_t + diff_stats + {cb_label}",
            make_random_forest(),
            X_train_dc_pca,
            y_train,
            X_test_dc_pca,
            y_test,
            target_columns,
            pca_metadata=pca_dc,
        )

        append_model_result(
            results,
            target_name,
            "XGBoost",
            f"metrics_t + {cb_label}",
            make_xgboost(),
            X_train_c_pca,
            y_train,
            X_test_c_pca,
            y_test,
            target_columns,
            pca_metadata=pca_c,
            skipped_reason="xgboost not installed" if XGBRegressor is None else None,
        )

        append_model_result(
            results,
            target_name,
            "XGBoost",
            f"metrics_t + diff_stats + {cb_label}",
            make_xgboost(),
            X_train_dc_pca,
            y_train,
            X_test_dc_pca,
            y_test,
            target_columns,
            pca_metadata=pca_dc,
            skipped_reason="xgboost not installed" if XGBRegressor is None else None,
        )

        append_model_result(
            results,
            target_name,
            "LightGBM",
            f"metrics_t + {cb_label}",
            make_lightgbm(),
            X_train_c_pca,
            y_train,
            X_test_c_pca,
            y_test,
            target_columns,
            pca_metadata=pca_c,
            skipped_reason="lightgbm not installed" if LGBMRegressor is None else None,
        )

        append_model_result(
            results,
            target_name,
            "LightGBM",
            f"metrics_t + diff_stats + {cb_label}",
            make_lightgbm(),
            X_train_dc_pca,
            y_train,
            X_test_dc_pca,
            y_test,
            target_columns,
            pca_metadata=pca_dc,
            skipped_reason="lightgbm not installed" if LGBMRegressor is None else None,
        )

        if include_mlp:
            append_model_result(
                results,
                target_name,
                "MLP",
                f"metrics_t + {cb_label}",
                make_mlp(),
                X_train_c_pca,
                y_train,
                X_test_c_pca,
                y_test,
                target_columns,
                pca_metadata=pca_c,
            )

            append_model_result(
                results,
                target_name,
                "MLP",
                f"metrics_t + diff_stats + {cb_label}",
                make_mlp(),
                X_train_dc_pca,
                y_train,
                X_test_dc_pca,
                y_test,
                target_columns,
                pca_metadata=pca_dc,
            )

    return {
        "target": target_name,
        "target_columns": target_columns,
        "split": {
            "train": int(len(y_train)),
            "validation": int(len(y_val)),
            "test": int(len(y_test)),
        },
        "results": results,
    }


def determine_targets(args):
    if args.metrics:
        return ["metrics"]
    if args.deltas:
        return ["deltas"]
    # --all and no explicit target both resolve to the same behavior.
    return ["metrics", "deltas"]


def print_results_table(task_results: list[dict]):
    rows = []

    for task in task_results:
        target = task["target"]
        for r in task["results"]:
            if r.get("skipped"):
                continue

            rows.append({
                "target": target,
                "model": r["model"],
                "features": r["feature_config"],
                "mae": r["mae"],
                "mse": r["mse"],
            })

    if not rows:
        print("No results to print.")
        return

    print()
    print("=" * 120)
    print("REGRESSION RESULTS")
    print("=" * 120)
    print(
        f"{'Target':10s} "
        f"{'Model':28s} "
        f"{'Features':58s} "
        f"{'MAE':>10s} "
        f"{'MSE':>10s}"
    )
    print("-" * 120)

    for row in rows:
        model = row["model"][:28]
        features = row["features"][:58]
        print(
            f"{row['target']:10s} "
            f"{model:28s} "
            f"{features:58s} "
            f"{row['mae']:10.6f} "
            f"{row['mse']:10.6f}"
        )

    print("=" * 120)
    print()


def print_best_summary(task_results: list[dict]):
    print("Best learned model per target")
    print("-" * 80)

    for task in task_results:
        target = task["target"]
        non_skipped = [
            r for r in task["results"]
            if not r.get("skipped") and not r["model"].startswith("Persistence")
        ]
        persistence = [
            r for r in task["results"]
            if not r.get("skipped") and r["model"].startswith("Persistence")
        ]

        if persistence:
            p = persistence[0]
            print(
                f"{target}: persistence MAE={p['mae']:.6f}, "
                f"MSE={p['mse']:.6f}"
            )

        if non_skipped:
            best = min(non_skipped, key=lambda r: r["mae"])
            print(
                f"{target}: best learned MAE={best['mae']:.6f}, "
                f"MSE={best['mse']:.6f} "
                f"({best['model']} / {best['feature_config']})"
            )

        print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)

    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument(
        "--metrics",
        action="store_true",
        help="Run next-state metric prediction only.",
    )
    target_group.add_argument(
        "--deltas",
        action="store_true",
        help="Run architecture-delta prediction only.",
    )
    target_group.add_argument(
        "--all",
        action="store_true",
        help="Run both next-state metric prediction and delta prediction. This is the default.",
    )

    parser.add_argument(
        "--no-codebert",
        action="store_true",
        help="Skip CodeBERT feature configurations.",
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        default=50,
        help="Fixed number of PCA components for CodeBERT. Used unless --pca-variance is set.",
    )
    parser.add_argument(
        "--pca-variance",
        type=float,
        default=None,
        help="Select PCA components to retain this explained variance, e.g. 0.90. Overrides --pca-components.",
    )
    parser.add_argument(
        "--include-mlp",
        action="store_true",
        help="Also run MLP regressors for CodeBERT feature configurations.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write machine-readable JSON results.",
    )

    args = parser.parse_args()

    if args.pca_variance is not None and not (0.0 < args.pca_variance <= 1.0):
        raise ValueError("--pca-variance must be in the interval (0, 1].")

    dataset_dir = Path(args.dataset)
    use_codebert = not args.no_codebert
    targets = determine_targets(args)

    (
        X_metrics,
        X_diff,
        X_codebert,
        X_diff_codebert,
        y_metrics,
        y_deltas,
        load_metadata,
    ) = load_samples(dataset_dir, use_codebert=use_codebert)

    task_results = []

    if "metrics" in targets:
        task_results.append(
            run_regression_for_target(
                target_name="metrics",
                y=y_metrics,
                X_metrics=X_metrics,
                X_diff=X_diff,
                X_codebert=X_codebert,
                X_diff_codebert=X_diff_codebert,
                use_codebert=use_codebert,
                pca_components=args.pca_components,
                pca_variance=args.pca_variance,
                include_mlp=args.include_mlp,
            )
        )

    if "deltas" in targets:
        task_results.append(
            run_regression_for_target(
                target_name="deltas",
                y=y_deltas,
                X_metrics=X_metrics,
                X_diff=X_diff,
                X_codebert=X_codebert,
                X_diff_codebert=X_diff_codebert,
                use_codebert=use_codebert,
                pca_components=args.pca_components,
                pca_variance=args.pca_variance,
                include_mlp=args.include_mlp,
            )
        )

    split_n = len(y_metrics)
    train_end = int(split_n * 0.7)
    val_end = int(split_n * 0.85)

    output = {
        "dataset": str(dataset_dir),
        "task": "architecture_regression",
        "targets_requested": targets,
        "features": {
            "input_metric_features": INPUT_METRIC_FEATURES,
            "target_metric_features": TARGET_METRIC_FEATURES,
            "diff_features": DIFF_FEATURES,
            "codebert_enabled": use_codebert,
            "pca_components": args.pca_components,
            "pca_variance": args.pca_variance,
            "pca_selection": "variance" if args.pca_variance is not None else "fixed_components",
            "mlp_enabled": args.include_mlp,
        },
        "split": {
            "samples": int(split_n),
            "train": int(train_end),
            "validation": int(val_end - train_end),
            "test": int(split_n - val_end),
        },
        "load_metadata": load_metadata,
        "results": task_results,
    }

    print()
    print(f"Dataset: {dataset_dir}")
    print(f"Samples: {split_n}")
    print(f"Train: {train_end}")
    print(f"Validation: {val_end - train_end}")
    print(f"Test: {split_n - val_end}")
    print(f"Targets: {', '.join(targets)}")
    print(f"Input architecture metrics: {', '.join(INPUT_METRIC_FEATURES)}")
    print(f"Regression target metrics: {', '.join(TARGET_METRIC_FEATURES)}")
    print(f"CodeBERT: {'enabled' if use_codebert else 'disabled'}")

    if use_codebert:
        if args.pca_variance is not None:
            print(f"PCA: target explained variance = {args.pca_variance}")
        else:
            print(f"PCA: fixed components = {args.pca_components}")

    print_results_table(task_results)
    print_best_summary(task_results)

    if args.json_out:
        json_out = Path(args.json_out)
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(f"JSON results written to: {json_out}")


if __name__ == "__main__":
    main()
