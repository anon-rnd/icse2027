#!/usr/bin/env python3
"""
Create a human-readable full_results.txt supplement from an experiment run directory.

The script scans a run directory recursively for JSON and CSV result files produced by
this architecture-impact prediction pipeline. It recognizes:

- regression JSON files with task == "architecture_regression"
- classification JSON files with task == "architectural_impact_classification"
- run_config.json
- generic CSV summaries, including threshold sensitivity CSV files

Usage:
    python make_supplements.py runs/202606_threshold_sensitivity
    python make_supplements.py runs/my_run --out full_results.txt
    python make_supplements.py runs/my_run --out supplements/full_results.txt

The default output path is <run_dir>/full_results.txt.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import textwrap
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def fmt_value(value: Any, digits: int = 6) -> str:
    """Format values compactly for ASCII tables."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return str(value)
        if abs(value) >= 1000:
            return f"{value:.2f}"
        if abs(value) >= 10:
            return f"{value:.3f}"
        return f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return str(value)


def fmt_percent(value: Any, digits: int = 2) -> str:
    if value is None:
        return ""
    try:
        return f"{100.0 * float(value):.{digits}f}%"
    except Exception:
        return str(value)


def human_path(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def section(title: str, level: int = 1) -> str:
    if level == 1:
        line = "=" * len(title)
    elif level == 2:
        line = "-" * len(title)
    else:
        line = "~" * len(title)
    return f"{title}\n{line}\n"


def render_table(headers: list[str], rows: list[list[Any]], max_width: int | None = 160) -> str:
    """Render an ASCII table with simple column width calculation."""
    if not rows:
        return "(no rows)\n"

    formatted_rows = [[fmt_value(cell) for cell in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in formatted_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    # Soft cap very wide text columns.
    if max_width is not None:
        total = sum(widths) + 3 * (len(widths) - 1)
        if total > max_width:
            overflow = total - max_width
            # Prefer shrinking the widest text columns, but keep numeric columns readable.
            for _ in range(overflow):
                widest = max(range(len(widths)), key=lambda i: widths[i])
                if widths[widest] <= 18:
                    break
                widths[widest] -= 1

    def truncate(s: str, width: int) -> str:
        if len(s) <= width:
            return s
        if width <= 3:
            return s[:width]
        return s[: width - 1] + "…"

    def row_line(row: list[str]) -> str:
        return " | ".join(truncate(row[i], widths[i]).ljust(widths[i]) for i in range(len(widths)))

    out = []
    out.append(row_line(headers))
    out.append("-+-".join("-" * w for w in widths))
    for row in formatted_rows:
        out.append(row_line(row))
    return "\n".join(out) + "\n"


def render_key_values(data: dict[str, Any], keys: list[str] | None = None, indent: int = 0) -> str:
    if keys is None:
        keys = list(data.keys())
    pad = " " * indent
    lines = []
    for key in keys:
        if key not in data:
            continue
        value = data[key]
        if isinstance(value, dict):
            lines.append(f"{pad}{key}:")
            for sub_key, sub_val in value.items():
                if isinstance(sub_val, (dict, list)):
                    lines.append(f"{pad}  {sub_key}: {json.dumps(sub_val, ensure_ascii=False)}")
                else:
                    lines.append(f"{pad}  {sub_key}: {fmt_value(sub_val)}")
        elif isinstance(value, list):
            lines.append(f"{pad}{key}: {', '.join(fmt_value(v) for v in value)}")
        else:
            lines.append(f"{pad}{key}: {fmt_value(value)}")
    return "\n".join(lines) + ("\n" if lines else "")


def safe_load_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open(encoding="utf-8") as f:
            value = json.load(f)
        return value if isinstance(value, dict) else None
    except Exception:
        return None


def get_repo_name(data: dict[str, Any], path: Path, run_dir: Path) -> str:
    dataset = data.get("dataset")
    if dataset:
        return Path(str(dataset)).name
    try:
        rel = path.relative_to(run_dir)
        if len(rel.parts) >= 2:
            return rel.parts[-2]
    except ValueError:
        pass
    return path.parent.name


def get_nested(data: dict[str, Any], path: str, default: Any = None) -> Any:
    cur: Any = data
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class JsonFile:
    path: Path
    data: dict[str, Any]


# ---------------------------------------------------------------------------
# Regression report
# ---------------------------------------------------------------------------


def iter_regression_results(data: dict[str, Any]) -> Iterable[dict[str, Any]]:
    """Yield flat regression result rows from the nested task structure."""
    for task in data.get("results", []):
        if not isinstance(task, dict):
            continue
        target = task.get("target", "")
        for result in task.get("results", []):
            if not isinstance(result, dict):
                continue
            row = dict(result)
            row.setdefault("target", target)
            yield row


def is_regression_baseline(row: dict[str, Any]) -> bool:
    model = str(row.get("model", "")).lower()
    return (
        model.startswith("persistence")
        or model.startswith("zero")
        or "baseline" in model and ("persistence" in model or "zero" in model)
    )


def render_regression_file(jf: JsonFile, run_dir: Path) -> str:
    data = jf.data
    repo = get_repo_name(data, jf.path, run_dir)
    rows = list(iter_regression_results(data))

    out: list[str] = []
    out.append(section(f"Regression: {repo}", level=2))
    out.append(f"Source JSON: {human_path(jf.path, run_dir)}\n\n")

    out.append("Split and feature configuration\n")
    out.append("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n")
    out.append(render_key_values(data, ["targets_requested", "split", "features", "load_metadata"]))
    out.append("\n")

    if not rows:
        out.append("No regression result rows found.\n\n")
        return "".join(out)

    # Best summary by target.
    best_rows = []
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if not r.get("skipped"):
            grouped[str(r.get("target", ""))].append(r)

    for target, target_rows in sorted(grouped.items()):
        baselines = [r for r in target_rows if is_regression_baseline(r)]
        learned = [r for r in target_rows if not is_regression_baseline(r)]
        best_baseline = min(baselines, key=lambda r: float(r.get("mae", math.inf)), default=None)
        best_learned = min(learned, key=lambda r: float(r.get("mae", math.inf)), default=None)
        if best_baseline:
            best_rows.append([
                target,
                "baseline",
                best_baseline.get("model"),
                best_baseline.get("feature_config"),
                best_baseline.get("mae"),
                best_baseline.get("mse"),
            ])
        if best_learned:
            best_rows.append([
                target,
                "best learned",
                best_learned.get("model"),
                best_learned.get("feature_config"),
                best_learned.get("mae"),
                best_learned.get("mse"),
            ])

    out.append("Best regression results\n")
    out.append("~~~~~~~~~~~~~~~~~~~~~~~\n")
    out.append(render_table(["target", "type", "model", "features", "MAE", "MSE"], best_rows))
    out.append("\n")

    # Full aggregate table.
    full_rows = []
    for r in rows:
        if r.get("skipped"):
            full_rows.append([
                r.get("target"),
                r.get("model"),
                r.get("feature_config"),
                "SKIPPED",
                r.get("reason", ""),
                "",
            ])
        else:
            pca = r.get("pca") or {}
            pca_label = ""
            if pca:
                pca_label = f"{pca.get('pca_components_actual', '')} comps, {fmt_percent(pca.get('pca_explained_variance'), 2)} var"
            full_rows.append([
                r.get("target"),
                r.get("model"),
                r.get("feature_config"),
                r.get("mae"),
                r.get("mse"),
                pca_label,
            ])

    out.append("All regression results: aggregate metrics\n")
    out.append("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n")
    out.append(render_table(["target", "model", "features", "MAE", "MSE", "PCA"], full_rows, max_width=190))
    out.append("\n")

    # Per-metric table.
    per_metric_rows = []
    for r in rows:
        if r.get("skipped"):
            continue
        per_metric = r.get("per_metric") or {}
        for metric_name, metric_values in per_metric.items():
            per_metric_rows.append([
                r.get("target"),
                r.get("model"),
                r.get("feature_config"),
                metric_name,
                metric_values.get("mae"),
                metric_values.get("mse"),
            ])

    if per_metric_rows:
        out.append("All regression results: per-target-metric errors\n")
        out.append("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n")
        out.append(render_table(["target", "model", "features", "metric", "MAE", "MSE"], per_metric_rows, max_width=190))
        out.append("\n")

    # PCA rows, deduplicated.
    seen_pca: set[tuple[Any, ...]] = set()
    pca_rows = []
    for r in rows:
        pca = r.get("pca") or None
        if not pca:
            continue
        key = (
            r.get("target"),
            r.get("feature_config"),
            pca.get("pca_mode"),
            pca.get("pca_requested"),
            pca.get("pca_components_actual"),
            round(float(pca.get("pca_explained_variance", 0.0)), 8),
        )
        if key in seen_pca:
            continue
        seen_pca.add(key)
        pca_rows.append([
            r.get("target"),
            r.get("feature_config"),
            pca.get("pca_mode"),
            pca.get("pca_requested"),
            pca.get("pca_components_actual"),
            pca.get("pca_explained_variance"),
            pca.get("num_non_codebert_features"),
            pca.get("codebert_embedding_dim"),
            pca.get("max_components"),
        ])

    if pca_rows:
        out.append("PCA details for regression CodeBERT configurations\n")
        out.append("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n")
        out.append(render_table(
            ["target", "features", "mode", "requested", "components", "explained var", "non-CB", "CB dim", "max comps"],
            pca_rows,
            max_width=190,
        ))
        out.append("\n")

    return "".join(out)


# ---------------------------------------------------------------------------
# Classification report
# ---------------------------------------------------------------------------


def metric_from_result(result: dict[str, Any], metric: str, tuned: bool = False) -> Any:
    key = "tuned_threshold_results" if tuned else "default_threshold_results"
    metrics = result.get(key)
    if isinstance(metrics, dict) and metric in metrics:
        return metrics.get(metric)
    # Fallback: tuned PR-AUC may be same as default if only scores matter.
    if tuned and metric in ("roc_auc", "pr_auc"):
        metrics = result.get("default_threshold_results")
        if isinstance(metrics, dict):
            return metrics.get(metric)
    return None


def is_arch_diff_model(name: str) -> bool:
    return "metrics_t + diff_stats" in name and "CodeBERT" not in name


def is_arch_diff_codebert_model(name: str) -> bool:
    return "metrics_t + diff_stats + PCA(CodeBERT" in name


def render_classifier_file(jf: JsonFile, run_dir: Path) -> str:
    data = jf.data
    repo = get_repo_name(data, jf.path, run_dir)
    results = [r for r in data.get("results", []) if isinstance(r, dict)]

    out: list[str] = []
    out.append(section(f"Classification: {repo}", level=2))
    out.append(f"Source JSON: {human_path(jf.path, run_dir)}\n\n")

    out.append("Label definition, split, balancing, and threshold tuning\n")
    out.append("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n")
    out.append(render_key_values(data, ["label_definition", "split", "class_balancing", "threshold_tuning", "features"]))
    out.append("\n")

    if not results:
        out.append("No classification result rows found.\n\n")
        return "".join(out)

    usable = [r for r in results if not r.get("skipped")]
    pr_candidates = [r for r in usable if metric_from_result(r, "pr_auc") is not None]
    best_pr = max(pr_candidates, key=lambda r: float(metric_from_result(r, "pr_auc") or -math.inf), default=None)
    best_f1 = max(usable, key=lambda r: float(metric_from_result(r, "f1", tuned=True) or -math.inf), default=None)
    arch_diff = [r for r in pr_candidates if is_arch_diff_model(str(r.get("model", "")))]
    arch_diff_cb = [r for r in pr_candidates if is_arch_diff_codebert_model(str(r.get("model", "")))]
    best_arch_diff = max(arch_diff, key=lambda r: float(metric_from_result(r, "pr_auc") or -math.inf), default=None)
    best_arch_diff_cb = max(arch_diff_cb, key=lambda r: float(metric_from_result(r, "pr_auc") or -math.inf), default=None)

    summary_rows = []
    for label, r in [
        ("best PR-AUC", best_pr),
        ("best tuned F1", best_f1),
        ("best Arch+Diff PR-AUC", best_arch_diff),
        ("best Arch+Diff+CB PR-AUC", best_arch_diff_cb),
    ]:
        if not r:
            continue
        summary_rows.append([
            label,
            r.get("model"),
            metric_from_result(r, "pr_auc"),
            r.get("tuned_threshold"),
            metric_from_result(r, "f1", tuned=True),
            metric_from_result(r, "precision", tuned=True),
            metric_from_result(r, "recall", tuned=True),
        ])

    if best_arch_diff and best_arch_diff_cb:
        base = float(metric_from_result(best_arch_diff, "pr_auc") or 0.0)
        cb = float(metric_from_result(best_arch_diff_cb, "pr_auc") or 0.0)
        gain = (cb - base) / base if base > 0 else None
        summary_rows.append(["Arch+Diff -> Arch+Diff+CB gain", "", gain, "", "", "", ""])

    out.append("Classification summary\n")
    out.append("~~~~~~~~~~~~~~~~~~~~~~\n")
    out.append(render_table(["summary", "model", "PR-AUC", "tuned thr.", "tuned F1", "tuned precision", "tuned recall"], summary_rows, max_width=190))
    out.append("\n")

    all_rows = []
    for r in results:
        if r.get("skipped"):
            all_rows.append([r.get("model"), "SKIPPED", r.get("reason", ""), "", "", "", "", "", "", "", "", ""])
            continue
        all_rows.append([
            r.get("model"),
            metric_from_result(r, "pr_auc"),
            metric_from_result(r, "roc_auc"),
            metric_from_result(r, "accuracy"),
            metric_from_result(r, "balanced_accuracy"),
            metric_from_result(r, "precision"),
            metric_from_result(r, "recall"),
            metric_from_result(r, "f1"),
            r.get("tuned_threshold"),
            metric_from_result(r, "precision", tuned=True),
            metric_from_result(r, "recall", tuned=True),
            metric_from_result(r, "f1", tuned=True),
        ])

    out.append("All classification results\n")
    out.append("~~~~~~~~~~~~~~~~~~~~~~~~~~\n")
    out.append(render_table(
        ["model", "PR-AUC", "ROC-AUC", "acc", "bal acc", "prec@0.5", "rec@0.5", "F1@0.5", "thr", "prec@thr", "rec@thr", "F1@thr"],
        all_rows,
        max_width=220,
    ))
    out.append("\n")

    cm_rows = []
    for r in usable:
        cm = get_nested(r, "tuned_threshold_results.confusion_matrix")
        if cm is None:
            cm = get_nested(r, "default_threshold_results.confusion_matrix")
        if cm is not None:
            cm_rows.append([r.get("model"), json.dumps(cm)])
    if cm_rows:
        out.append("Confusion matrices, tuned threshold when available\n")
        out.append("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n")
        out.append(render_table(["model", "confusion matrix [[TN, FP], [FN, TP]]"], cm_rows, max_width=200))
        out.append("\n")

    # PCA details from the top-level feature block.
    pca_rows = []
    features = data.get("features") or {}
    for key, value in features.items():
        if "pca" not in key.lower() or not isinstance(value, dict):
            continue
        pca_rows.append([
            key,
            value.get("pca_mode") or value.get("mode") or value.get("selection"),
            value.get("pca_requested") or value.get("requested") or features.get("codebert_pca_variance_requested") or features.get("codebert_pca_components_requested"),
            value.get("pca_components_actual") or value.get("components_actual") or value.get("actual_components"),
            value.get("pca_explained_variance") or value.get("explained_variance"),
            value.get("num_non_codebert_features"),
            value.get("codebert_embedding_dim"),
        ])
    if pca_rows:
        out.append("PCA details for classification CodeBERT configurations\n")
        out.append("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n")
        out.append(render_table(["feature block", "mode", "requested", "components", "explained var", "non-CB", "CB dim"], pca_rows, max_width=190))
        out.append("\n")

    return "".join(out)


# ---------------------------------------------------------------------------
# Cross-file summaries
# ---------------------------------------------------------------------------


def render_cross_repository_regression_summary(regression_files: list[JsonFile], run_dir: Path) -> str:
    rows = []
    for jf in regression_files:
        repo = get_repo_name(jf.data, jf.path, run_dir)
        all_rows = list(iter_regression_results(jf.data))
        for target in sorted({str(r.get("target", "")) for r in all_rows}):
            target_rows = [r for r in all_rows if str(r.get("target", "")) == target and not r.get("skipped")]
            baselines = [r for r in target_rows if is_regression_baseline(r)]
            learned = [r for r in target_rows if not is_regression_baseline(r)]
            best_baseline = min(baselines, key=lambda r: float(r.get("mae", math.inf)), default=None)
            best_learned = min(learned, key=lambda r: float(r.get("mae", math.inf)), default=None)
            if best_baseline or best_learned:
                rows.append([
                    repo,
                    target,
                    best_baseline.get("mae") if best_baseline else None,
                    best_learned.get("mae") if best_learned else None,
                    best_learned.get("model") if best_learned else None,
                    best_learned.get("feature_config") if best_learned else None,
                ])
    if not rows:
        return ""
    return section("Cross-repository regression summary", 1) + render_table(
        ["repository", "target", "baseline MAE", "best learned MAE", "best learned model", "features"],
        rows,
        max_width=190,
    ) + "\n"


def render_cross_repository_classification_summary(classifier_files: list[JsonFile], run_dir: Path) -> str:
    rows = []
    pr_gains = []
    cb_improves = 0
    compared = 0
    for jf in classifier_files:
        repo = get_repo_name(jf.data, jf.path, run_dir)
        usable = [r for r in jf.data.get("results", []) if isinstance(r, dict) and not r.get("skipped")]
        pr_candidates = [r for r in usable if metric_from_result(r, "pr_auc") is not None]
        arch_diff = [r for r in pr_candidates if is_arch_diff_model(str(r.get("model", "")))]
        arch_diff_cb = [r for r in pr_candidates if is_arch_diff_codebert_model(str(r.get("model", "")))]
        best_arch_diff = max(arch_diff, key=lambda r: float(metric_from_result(r, "pr_auc") or -math.inf), default=None)
        best_arch_diff_cb = max(arch_diff_cb, key=lambda r: float(metric_from_result(r, "pr_auc") or -math.inf), default=None)
        baseline = get_nested(jf.data, "split.positive_class_ratio_test")
        if best_arch_diff and best_arch_diff_cb:
            base = float(metric_from_result(best_arch_diff, "pr_auc") or 0.0)
            cb = float(metric_from_result(best_arch_diff_cb, "pr_auc") or 0.0)
            gain = (cb - base) / base if base > 0 else None
            if gain is not None:
                pr_gains.append(gain)
            compared += 1
            if cb > base:
                cb_improves += 1
            rows.append([
                repo,
                baseline,
                base,
                cb,
                gain,
                best_arch_diff.get("model"),
                best_arch_diff_cb.get("model"),
            ])
    if not rows:
        return ""
    out = []
    out.append(section("Cross-repository classification summary", 1))
    out.append(render_table(
        ["repository", "baseline PR-AUC", "best Arch+Diff", "best Arch+Diff+CB", "relative gain", "Arch+Diff model", "Arch+Diff+CB model"],
        rows,
        max_width=210,
    ))
    out.append("\n")
    if pr_gains:
        out.append("Aggregate classification summary\n")
        out.append("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n")
        out.append(f"Repositories compared: {compared}\n")
        out.append(f"CodeBERT improves PR-AUC: {cb_improves}/{compared}\n")
        out.append(f"Median relative PR-AUC gain: {fmt_percent(statistics.median(pr_gains), 1)}\n")
        out.append(f"Mean relative PR-AUC gain: {fmt_percent(statistics.mean(pr_gains), 1)}\n")
        out.append("\n")
    return "".join(out)


def render_pca_overview(regression_files: list[JsonFile], classifier_files: list[JsonFile], run_dir: Path) -> str:
    rows = []

    for jf in regression_files:
        repo = get_repo_name(jf.data, jf.path, run_dir)
        for r in iter_regression_results(jf.data):
            pca = r.get("pca") or None
            if not pca or r.get("skipped"):
                continue
            rows.append([
                repo,
                "regression",
                r.get("target"),
                r.get("feature_config"),
                pca.get("pca_mode"),
                pca.get("pca_requested"),
                pca.get("pca_components_actual"),
                pca.get("pca_explained_variance"),
            ])

    for jf in classifier_files:
        repo = get_repo_name(jf.data, jf.path, run_dir)
        features = jf.data.get("features") or {}
        for key, value in features.items():
            if "pca" not in key.lower() or not isinstance(value, dict):
                continue
            rows.append([
                repo,
                "classification",
                "impact",
                key,
                value.get("pca_mode") or value.get("mode") or value.get("selection"),
                value.get("pca_requested") or value.get("requested") or features.get("codebert_pca_variance_requested") or features.get("codebert_pca_components_requested"),
                value.get("pca_components_actual") or value.get("components_actual") or value.get("actual_components"),
                value.get("pca_explained_variance") or value.get("explained_variance"),
            ])

    # Deduplicate by all cells because the same PCA can be repeated per model.
    deduped = []
    seen: set[tuple[Any, ...]] = set()
    for row in rows:
        key = tuple(row)
        if key not in seen:
            seen.add(key)
            deduped.append(row)

    if not deduped:
        return ""

    out = []
    out.append(section("PCA overview", 1))
    out.append("This section reports PCA settings and retained components for CodeBERT feature configurations.\n")
    out.append("If pca_requested is 0.9, PCA retained at least 90% explained variance using the training split only.\n\n")
    out.append(render_table(["repository", "task", "target", "feature block", "mode", "requested", "components", "explained var"], deduped, max_width=220))
    out.append("\n")
    return "".join(out)


# ---------------------------------------------------------------------------
# CSV report
# ---------------------------------------------------------------------------


def render_csv_file(path: Path, run_dir: Path, max_rows: int = 200) -> str:
    try:
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            rows = list(reader)
    except Exception as exc:
        return section(f"CSV: {human_path(path, run_dir)}", 2) + f"Could not read CSV: {exc}\n\n"

    if not rows:
        return section(f"CSV: {human_path(path, run_dir)}", 2) + "(empty CSV)\n\n"

    header, data_rows = rows[0], rows[1:]
    displayed = data_rows[:max_rows]
    out = []
    out.append(section(f"CSV: {human_path(path, run_dir)}", 2))
    out.append(render_table(header, displayed, max_width=220))
    if len(data_rows) > max_rows:
        out.append(f"... omitted {len(data_rows) - max_rows} additional rows.\n")
    out.append("\n")
    return "".join(out)


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------


def collect_json_files(run_dir: Path) -> tuple[list[JsonFile], list[JsonFile], list[JsonFile], list[JsonFile]]:
    run_configs: list[JsonFile] = []
    regressions: list[JsonFile] = []
    classifiers: list[JsonFile] = []
    other_json: list[JsonFile] = []

    for path in sorted(run_dir.rglob("*.json")):
        data = safe_load_json(path)
        if data is None:
            continue
        name = path.name.lower()
        task = data.get("task")
        jf = JsonFile(path=path, data=data)
        if name == "run_config.json" or {"run_id", "repositories"}.intersection(data.keys()):
            run_configs.append(jf)
        elif task == "architecture_regression":
            regressions.append(jf)
        elif task == "architectural_impact_classification":
            classifiers.append(jf)
        else:
            other_json.append(jf)

    return run_configs, regressions, classifiers, other_json


def make_report(run_dir: Path, out_path: Path, include_other_json: bool = False, include_csv: bool = True) -> None:
    run_configs, regression_files, classifier_files, other_json = collect_json_files(run_dir)
    csv_files = sorted(run_dir.rglob("*.csv")) if include_csv else []

    parts: list[str] = []
    title = "Full Results Supplement"
    parts.append(section(title, 1))
    parts.append(f"Run directory: {run_dir.resolve()}\n")
    parts.append(f"Regression result JSON files: {len(regression_files)}\n")
    parts.append(f"Classification result JSON files: {len(classifier_files)}\n")
    parts.append(f"CSV files included: {len(csv_files)}\n\n")

    if run_configs:
        parts.append(section("Run configuration", 1))
        for jf in run_configs:
            parts.append(section(human_path(jf.path, run_dir), 2))
            parts.append(render_key_values(jf.data))
            parts.append("\n")

    if regression_files:
        parts.append(render_cross_repository_regression_summary(regression_files, run_dir))

    if classifier_files:
        parts.append(render_cross_repository_classification_summary(classifier_files, run_dir))

    pca = render_pca_overview(regression_files, classifier_files, run_dir)
    if pca:
        parts.append(pca)

    if regression_files:
        parts.append(section("Per-repository regression details", 1))
        for jf in sorted(regression_files, key=lambda x: (get_repo_name(x.data, x.path, run_dir), str(x.path))):
            parts.append(render_regression_file(jf, run_dir))

    if classifier_files:
        parts.append(section("Per-repository classification details", 1))
        for jf in sorted(classifier_files, key=lambda x: (get_repo_name(x.data, x.path, run_dir), str(x.path))):
            parts.append(render_classifier_file(jf, run_dir))

    if csv_files:
        parts.append(section("CSV summaries", 1))
        for path in csv_files:
            parts.append(render_csv_file(path, run_dir))

    if include_other_json and other_json:
        parts.append(section("Other JSON files", 1))
        for jf in other_json:
            parts.append(section(human_path(jf.path, run_dir), 2))
            snippet = json.dumps(jf.data, indent=2, ensure_ascii=False)
            if len(snippet) > 4000:
                snippet = snippet[:4000] + "\n... truncated ..."
            parts.append(snippet)
            parts.append("\n\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a human-readable full_results.txt supplement from a run directory.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("run_dir", type=Path, help="Directory containing one experiment run.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output text file. Defaults to <run_dir>/full_results.txt.",
    )
    parser.add_argument(
        "--include-other-json",
        action="store_true",
        help="Append truncated contents of unrecognized JSON files.",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Do not include CSV summaries.",
    )
    args = parser.parse_args()

    run_dir = args.run_dir
    if not run_dir.exists() or not run_dir.is_dir():
        raise SystemExit(f"Run directory does not exist or is not a directory: {run_dir}")

    out_path = args.out if args.out is not None else run_dir / "full_results.txt"
    make_report(
        run_dir=run_dir,
        out_path=out_path,
        include_other_json=args.include_other_json,
        include_csv=not args.no_csv,
    )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
