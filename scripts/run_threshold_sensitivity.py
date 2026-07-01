#!/usr/bin/env python3

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path


DEFAULT_REPOS = [
    "spring-framework",
    "junit-framework",
    "maven",
    "jenkins",
    "ghidra",
    "netty",
    "hibernate",
]


VARIANTS = [
    {
        "name": "lenient",
        "node_threshold": 1,
        "edge_threshold": 5,
        "cyclic_threshold": 1,
    },
    {
        "name": "primary",
        "node_threshold": 2,
        "edge_threshold": 10,
        "cyclic_threshold": 1,
    },
]


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def pr_auc(result: dict) -> float | None:
    default = result.get("default_threshold_results")
    if not default:
        return None
    return default.get("pr_auc")


def best_matching(results: list[dict], predicate):
    candidates = [
        r for r in results
        if not r.get("skipped")
        and predicate(r.get("model", ""))
        and pr_auc(r) is not None
    ]
    if not candidates:
        return None
    return max(candidates, key=pr_auc)


def summarize_classifier_json(path: Path) -> dict:
    data = load_json(path)
    results = data["results"]

    # This is the paper's "Arch+Diff" / former "Diff-only" family:
    # metrics_t + diff_stats, without CodeBERT.
    best_arch_diff = best_matching(
        results,
        lambda name: (
            "metrics_t + diff_stats" in name
            and "CodeBERT" not in name
        ),
    )

    # This is the paper's "Arch+Diff+CB" family.
    best_arch_diff_cb = best_matching(
        results,
        lambda name: (
            "metrics_t + diff_stats + PCA(CodeBERT" in name
        ),
    )

    split = data["split"]

    out = {
        "test_samples": split["test"],
        "test_positive_ratio": split["positive_class_ratio_test"],
        "baseline_pr_auc": split["positive_class_ratio_test"],
        "arch_diff_pr_auc": pr_auc(best_arch_diff) if best_arch_diff else None,
        "arch_diff_model": best_arch_diff["model"] if best_arch_diff else None,
        "arch_diff_cb_pr_auc": pr_auc(best_arch_diff_cb) if best_arch_diff_cb else None,
        "arch_diff_cb_model": best_arch_diff_cb["model"] if best_arch_diff_cb else None,
    }

    if out["arch_diff_pr_auc"] is not None and out["arch_diff_cb_pr_auc"] is not None:
        out["relative_gain"] = (
            (out["arch_diff_cb_pr_auc"] - out["arch_diff_pr_auc"])
            / out["arch_diff_pr_auc"]
        )
        out["cb_improves"] = out["arch_diff_cb_pr_auc"] > out["arch_diff_pr_auc"]
    else:
        out["relative_gain"] = None
        out["cb_improves"] = None

    return out


def run_classifier(
    repo: str,
    variant: dict,
    out_dir: Path,
    dataset_root: Path,
    pca_variance: float,
    balance_classes: bool,
):
    repo_dataset = dataset_root / repo
    repo_out = out_dir / variant["name"] / repo
    repo_out.mkdir(parents=True, exist_ok=True)

    json_out = repo_out / "classifier.json"
    log_out = repo_out / "classifier.log"

    cmd = [
        sys.executable,
        "baseline_arch_classifier.py",
        "--dataset",
        str(repo_dataset),
        "--node-threshold",
        str(variant["node_threshold"]),
        "--edge-threshold",
        str(variant["edge_threshold"]),
        "--cyclic-threshold",
        str(variant["cyclic_threshold"]),
        "--pca-variance",
        str(pca_variance),
        "--json-out",
        str(json_out),
    ]

    if balance_classes:
        cmd.append("--balance-classes")

    print()
    print("=" * 100)
    print(f"Variant: {variant['name']} | Repo: {repo}")
    print(" ".join(cmd))
    print("=" * 100)

    with log_out.open("w", encoding="utf-8") as log:
        subprocess.run(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )

    return json_out


def format_float(x, digits=3):
    if x is None:
        return ""
    return f"{x:.{digits}f}"


def format_percent(x, digits=1):
    if x is None:
        return ""
    return f"{100 * x:.{digits}f}\\%"


def write_by_repo_csv(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "variant",
        "repo",
        "node_threshold",
        "edge_threshold",
        "cyclic_threshold",
        "test_samples",
        "test_positive_ratio",
        "baseline_pr_auc",
        "arch_diff_pr_auc",
        "arch_diff_model",
        "arch_diff_cb_pr_auc",
        "arch_diff_cb_model",
        "relative_gain",
        "cb_improves",
    ]

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_rows(rows: list[dict]) -> list[dict]:
    aggregated = []

    for variant in sorted(set(r["variant"] for r in rows)):
        subset = [r for r in rows if r["variant"] == variant]

        baseline = [r["baseline_pr_auc"] for r in subset if r["baseline_pr_auc"] is not None]
        arch_diff = [r["arch_diff_pr_auc"] for r in subset if r["arch_diff_pr_auc"] is not None]
        arch_diff_cb = [r["arch_diff_cb_pr_auc"] for r in subset if r["arch_diff_cb_pr_auc"] is not None]
        gains = [r["relative_gain"] for r in subset if r["relative_gain"] is not None]
        positive_ratios = [r["test_positive_ratio"] for r in subset]

        aggregated.append({
            "variant": variant,
            "positive_min": min(positive_ratios),
            "positive_max": max(positive_ratios),
            "median_baseline": statistics.median(baseline),
            "median_arch_diff": statistics.median(arch_diff),
            "median_arch_diff_cb": statistics.median(arch_diff_cb),
            "median_relative_gain": statistics.median(gains),
            "cb_improves_count": sum(1 for r in subset if r["cb_improves"]),
            "repo_count": len(subset),
        })

    return aggregated


def write_latex_table(aggregated: list[dict], path: Path):
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\scriptsize")
    lines.append(
        r"\caption{Sensitivity of architecture-impact classification to the node and edge thresholds. "
        r"The cyclic-component threshold is fixed at one. Values report medians across repositories.}"
    )
    lines.append(r"\label{tab:threshold-sensitivity}")
    lines.append(r"\begin{tabular}{lrrrrr}")
    lines.append(r"\hline")
    lines.append(
        r"Criterion & Pos. range & Baseline & Arch+Diff & Arch+Diff+CB & CB improves \\"
    )
    lines.append(r"\hline")

    # Preserve intended order.
    order = {"lenient": 0, "primary": 1}
    aggregated = sorted(aggregated, key=lambda r: order.get(r["variant"], 99))

    for r in aggregated:
        pos_range = (
            f"{100 * r['positive_min']:.1f}--"
            f"{100 * r['positive_max']:.1f}\\%"
        )

        lines.append(
            f"{r['variant'].capitalize()} & "
            f"{pos_range} & "
            f"{format_float(r['median_baseline'])} & "
            f"{format_float(r['median_arch_diff'])} & "
            f"{format_float(r['median_arch_diff_cb'])} & "
            f"{r['cb_improves_count']}/{r['repo_count']} \\\\"
        )

    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        default="dataset",
        help="Root dataset directory.",
    )
    parser.add_argument(
        "--runs-dir",
        default="runs",
        help="Root directory for run outputs.",
    )
    parser.add_argument(
        "--run-id",
        default="threshold_sensitivity",
        help="Name of the sensitivity run directory.",
    )
    parser.add_argument(
        "--repos",
        nargs="+",
        default=DEFAULT_REPOS,
    )
    parser.add_argument(
        "--pca-variance",
        type=float,
        default=0.9,
    )
    parser.add_argument(
        "--no-balance-classes",
        action="store_true",
        help="Disable class balancing. Normally keep balancing enabled.",
    )
    args = parser.parse_args()

    out_dir = Path(args.runs_dir) / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for variant in VARIANTS:
        for repo in args.repos:
            json_path = run_classifier(
                repo=repo,
                variant=variant,
                out_dir=out_dir,
                dataset_root=Path(args.dataset_root),
                pca_variance=args.pca_variance,
                balance_classes=not args.no_balance_classes,
            )

            summary = summarize_classifier_json(json_path)

            rows.append({
                "variant": variant["name"],
                "repo": repo,
                "node_threshold": variant["node_threshold"],
                "edge_threshold": variant["edge_threshold"],
                "cyclic_threshold": variant["cyclic_threshold"],
                **summary,
            })

    by_repo_csv = out_dir / "threshold_sensitivity_by_repo.csv"
    write_by_repo_csv(rows, by_repo_csv)

    aggregated = aggregate_rows(rows)

    aggregate_csv = out_dir / "threshold_sensitivity_aggregate.csv"
    with aggregate_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(aggregated[0].keys()))
        writer.writeheader()
        writer.writerows(aggregated)

    latex_path = out_dir / "threshold_sensitivity_table.tex"
    write_latex_table(aggregated, latex_path)

    print()
    print("=" * 100)
    print("Threshold sensitivity complete")
    print("=" * 100)
    print(f"By-repository CSV: {by_repo_csv}")
    print(f"Aggregate CSV:     {aggregate_csv}")
    print(f"LaTeX table:       {latex_path}")
    print()

    for r in aggregated:
        print(
            f"{r['variant']:8s} "
            f"baseline={r['median_baseline']:.3f} "
            f"arch+diff={r['median_arch_diff']:.3f} "
            f"arch+diff+cb={r['median_arch_diff_cb']:.3f} "
            f"cb_improves={r['cb_improves_count']}/{r['repo_count']}"
        )


if __name__ == "__main__":
    main()