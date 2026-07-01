#!/usr/bin/env python3

import argparse
import json
import subprocess
from datetime import datetime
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


def run_command(cmd, logfile):
    print()
    print("=" * 80)
    print("RUNNING:")
    print(" ".join(cmd))
    print("=" * 80)

    with open(logfile, "w", encoding="utf-8") as log:
        process = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        log.write(process.stdout)
        print(process.stdout)

        if process.returncode != 0:
            raise RuntimeError(
                f"Command failed with exit code {process.returncode}: "
                f"{' '.join(cmd)}"
            )


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def expected_codebert_path(dataset_dir: Path, sample: dict) -> Path:
    """
    Derive the expected CodeBERT embedding path from the commit_embedding field.

    Existing samples point to files like:
        commit_embeddings/000001_commit_embedding.json

    CodeBERT files are expected at:
        codebert_embeddings/000001_codebert.npy
    """
    old_path = Path(sample["commit_embedding"])
    filename = old_path.name.replace("_commit_embedding.json", "_codebert.npy")
    return dataset_dir / "codebert_embeddings" / filename


def check_codebert_embeddings(dataset_dir: Path, max_examples: int = 10) -> dict:
    """
    Check whether CodeBERT embeddings exist for all samples in a dataset.

    Returns a dictionary with:
      - available: True only if every sample has a corresponding embedding
      - total_samples
      - found_embeddings
      - missing_embeddings
      - missing_examples
    """
    samples_path = dataset_dir / "samples.jsonl"
    codebert_dir = dataset_dir / "codebert_embeddings"

    if not samples_path.exists():
        raise FileNotFoundError(f"Could not find {samples_path}")

    if not codebert_dir.exists():
        total_samples = sum(1 for _ in load_jsonl(samples_path))
        return {
            "available": False,
            "reason": "codebert_embeddings directory does not exist",
            "total_samples": total_samples,
            "found_embeddings": 0,
            "missing_embeddings": total_samples,
            "missing_examples": [],
        }

    total = 0
    found = 0
    missing = 0
    missing_examples = []

    for sample in load_jsonl(samples_path):
        total += 1
        emb_path = expected_codebert_path(dataset_dir, sample)

        if emb_path.exists():
            found += 1
        else:
            missing += 1
            if len(missing_examples) < max_examples:
                missing_examples.append(str(emb_path))

    return {
        "available": missing == 0,
        "reason": "all embeddings found" if missing == 0 else "missing embeddings",
        "total_samples": total,
        "found_embeddings": found,
        "missing_embeddings": missing,
        "missing_examples": missing_examples,
    }


def pca_args(args):
    """
    Return PCA command-line arguments for downstream scripts.

    If --pca-variance is provided, it takes precedence over --pca-components.
    The called scripts must support --pca-variance before this option is used.
    """
    if args.pca_variance is not None:
        return ["--pca-variance", str(args.pca_variance)]

    return ["--pca-components", str(args.pca_components)]


def classifier_common_args(args):
    cmd = []

    if args.balance_classes:
        cmd.append("--balance-classes")

    return cmd


def regression_args(args, use_codebert: bool):
    """Return command-line arguments for baseline_arch_regressions.py."""
    cmd = ["--all"]

    if use_codebert:
        cmd.extend(pca_args(args))
    else:
        cmd.append("--no-codebert")

    return cmd


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def find_target_result(regression_json: dict, target_name: str):
    for task in regression_json.get("results", []):
        if task.get("target") == target_name:
            return task
    return None


def summarize_target(task: dict | None) -> dict:
    if task is None:
        return {
            "persistence": None,
            "best_learned": None,
        }

    valid_results = [r for r in task.get("results", []) if not r.get("skipped")]
    persistence_results = [
        r for r in valid_results
        if str(r.get("model", "")).startswith("Persistence")
    ]
    learned_results = [
        r for r in valid_results
        if not str(r.get("model", "")).startswith("Persistence")
    ]

    persistence = persistence_results[0] if persistence_results else None
    best_learned = min(learned_results, key=lambda r: r["mae"]) if learned_results else None

    return {
        "persistence": persistence,
        "best_learned": best_learned,
    }


def summarize_regression_results(repo: str, json_path: Path) -> dict:
    data = load_json(json_path)

    metrics_task = find_target_result(data, "metrics")
    deltas_task = find_target_result(data, "deltas")

    return {
        "repository": repo,
        "json_path": str(json_path),
        "metrics": summarize_target(metrics_task),
        "deltas": summarize_target(deltas_task),
    }


def value_or_none(summary: dict, target: str, result_kind: str, metric: str):
    result = summary.get(target, {}).get(result_kind)
    if result is None:
        return None
    return result.get(metric)


def format_float(value, digits=6):
    if value is None:
        return "--"
    return f"{value:.{digits}f}"


def print_regression_table(regression_summaries: list[dict]):
    print()
    print("=" * 110)
    print("TABLE 2: REGRESSION RESULTS")
    print("=" * 110)
    print(
        f"{'Repository':22s} "
        f"{'Metrics Persist MAE':>20s} "
        f"{'Best Metrics MAE':>18s} "
        f"{'Delta Persist MAE':>20s} "
        f"{'Best Delta MAE':>16s}"
    )
    print("-" * 110)

    for s in regression_summaries:
        repo = s["repository"]
        metrics_persist = value_or_none(s, "metrics", "persistence", "mae")
        metrics_best = value_or_none(s, "metrics", "best_learned", "mae")
        deltas_persist = value_or_none(s, "deltas", "persistence", "mae")
        deltas_best = value_or_none(s, "deltas", "best_learned", "mae")

        print(
            f"{repo:22s} "
            f"{format_float(metrics_persist):>20s} "
            f"{format_float(metrics_best):>18s} "
            f"{format_float(deltas_persist):>20s} "
            f"{format_float(deltas_best):>16s}"
        )

    print("=" * 110)
    print()

    print("Best learned regression configurations")
    print("-" * 110)
    for s in regression_summaries:
        repo = s["repository"]
        for target in ["metrics", "deltas"]:
            best = s.get(target, {}).get("best_learned")
            if best is None:
                print(f"{repo:22s} {target:8s}: --")
            else:
                print(
                    f"{repo:22s} {target:8s}: "
                    f"{best['model']} / {best['feature_config']} "
                    f"(MAE={best['mae']:.6f}, MSE={best['mse']:.6f})"
                )
    print()


def latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def create_regression_latex_table(regression_summaries: list[dict]) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{TODO}",
        r"\label{tab:regression-results}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrr}",
        r"\hline",
        r"Repository & Metrics Persistence MAE & Best Metrics MAE & Delta Persistence MAE & Best Delta MAE \\",
        r"\hline",
    ]

    for s in regression_summaries:
        repo = latex_escape(s["repository"])
        metrics_persist = value_or_none(s, "metrics", "persistence", "mae")
        metrics_best = value_or_none(s, "metrics", "best_learned", "mae")
        deltas_persist = value_or_none(s, "deltas", "persistence", "mae")
        deltas_best = value_or_none(s, "deltas", "best_learned", "mae")

        lines.append(
            f"{repo} & "
            f"{format_float(metrics_persist, digits=3)} & "
            f"{format_float(metrics_best, digits=3)} & "
            f"{format_float(deltas_persist, digits=3)} & "
            f"{format_float(deltas_best, digits=3)} \\\\" 
        )

    lines.extend([
        r"\hline",
        r"\end{tabular*}",
        r"\end{table*}",
        "",
    ])

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repos",
        nargs="+",
        default=DEFAULT_REPOS,
        help="Repositories to evaluate",
    )

    parser.add_argument(
        "--runs-dir",
        default="runs",
        help="Root directory for experiment runs",
    )

    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional custom run id",
    )

    parser.add_argument(
        "--no-codebert",
        action="store_true",
        help="Force all experiments to run without CodeBERT features.",
    )

    parser.add_argument(
        "--balance-classes",
        action="store_true",
        help="Pass --balance-classes to classification experiments.",
    )

    parser.add_argument(
        "--pca-components",
        type=int,
        default=50,
        help=(
            "Number of PCA components for CodeBERT experiments. "
            "Used only when --pca-variance is not set."
        ),
    )

    parser.add_argument(
        "--pca-variance",
        type=float,
        default=None,
        help=(
            "Target explained variance for PCA, e.g. 0.90. "
            "If set, this is passed to downstream CodeBERT scripts instead "
            "of --pca-components. The downstream scripts must support this option."
        ),
    )

    parser.add_argument(
        "--create-latex-table",
        action="store_true",
        help="Create a LaTeX table for the compact regression results summary.",
    )

    args = parser.parse_args()

    if args.pca_variance is not None and not (0.0 < args.pca_variance <= 1.0):
        raise ValueError("--pca-variance must be in the interval (0, 1].")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.run_id:
        run_id = args.run_id
    else:
        if args.no_codebert:
            run_id = "first_parent_no_codebert"
        else:
            if args.pca_variance is not None:
                pca_label = f"pca_var_{str(args.pca_variance).replace('.', '_')}"
            else:
                pca_label = f"pca_{args.pca_components}"
            run_id = f"first_parent_auto_codebert_{pca_label}"

        if args.balance_classes:
            run_id += "_balanced"

    run_dir = Path(args.runs_dir) / f"{timestamp}_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print()
    print(f"Run directory: {run_dir}")
    print()

    config = {
        "timestamp": timestamp,
        "run_id": run_id,
        "repositories": args.repos,
        "no_codebert_forced": args.no_codebert,
        "balance_classes": args.balance_classes,
        "pca_components": args.pca_components,
        "pca_variance": args.pca_variance,
        "create_latex_table": args.create_latex_table,
        "dataset_builder_assumption": "first_parent",
        "java_diff_only": True,
    }

    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    #
    # Dataset overview
    #

    run_command(
        [
            "pixi",
            "run",
            "python",
            "dataset_stats_table.py",
            "--repos",
            *args.repos,
            "--generate-latex",
        ],
        run_dir / "dataset_stats_table.log",
    )

    run_command(
        [
            "pixi",
            "run",
            "python",
            "analyze_empty_diffs.py",
            "--repos",
            *args.repos,
        ],
        run_dir / "analyze_empty_diffs.log",
    )

    #
    # Per-repository experiments
    #

    codebert_usage = {}
    regression_summaries = []

    for repo in args.repos:
        print()
        print("#" * 80)
        print(f"Repository: {repo}")
        print("#" * 80)

        repo_dataset = f"dataset/{repo}"
        dataset_dir = Path(repo_dataset)

        repo_dir = run_dir / repo
        repo_dir.mkdir(parents=True, exist_ok=True)

        #
        # Check CodeBERT availability.
        #

        if args.no_codebert:
            embedding_status = {
                "available": False,
                "reason": "disabled via --no-codebert",
                "total_samples": None,
                "found_embeddings": None,
                "missing_embeddings": None,
                "missing_examples": [],
            }
            use_codebert = False
        else:
            embedding_status = check_codebert_embeddings(dataset_dir)
            use_codebert = bool(embedding_status["available"])

        codebert_usage[repo] = {
            "used_codebert": use_codebert,
            "embedding_status": embedding_status,
        }

        with open(repo_dir / "codebert_status.json", "w", encoding="utf-8") as f:
            json.dump(codebert_usage[repo], f, indent=2)

        if use_codebert:
            print(
                f"CodeBERT: enabled for {repo} "
                f"({embedding_status['found_embeddings']}/"
                f"{embedding_status['total_samples']} embeddings found)"
            )
        else:
            print(f"CodeBERT: disabled for {repo} ({embedding_status['reason']})")
            if embedding_status.get("missing_embeddings") is not None:
                print(
                    f"Embeddings found/missing: "
                    f"{embedding_status['found_embeddings']}/"
                    f"{embedding_status['missing_embeddings']}"
                )
            if embedding_status.get("missing_examples"):
                print("Missing embedding examples:")
                for example in embedding_status["missing_examples"]:
                    print(f"  {example}")

        #
        # Regression experiments: metrics and deltas in one unified script.
        #

        regression_json = repo_dir / "arch_regressions.json"

        run_command(
            [
                "pixi",
                "run",
                "python",
                "baseline_arch_regressions.py",
                "--dataset",
                repo_dataset,
                *regression_args(args, use_codebert),
                "--json-out",
                str(regression_json),
            ],
            repo_dir / "arch_regressions.log",
        )

        regression_summaries.append(
            summarize_regression_results(repo=repo, json_path=regression_json)
        )

        #
        # Classification experiments.
        #

        if use_codebert:
            #
            # Classification + CodeBERT
            #

            run_command(
                [
                    "pixi",
                    "run",
                    "python",
                    "baseline_arch_classifier.py",
                    "--dataset",
                    repo_dataset,
                    *classifier_common_args(args),
                    *pca_args(args),
                    "--json-out",
                    str(repo_dir / "classifier_codebert.json"),
                ],
                repo_dir / "classifier_codebert.log",
            )

        else:
            #
            # Classification without CodeBERT
            #

            run_command(
                [
                    "pixi",
                    "run",
                    "python",
                    "baseline_arch_classifier.py",
                    "--dataset",
                    repo_dataset,
                    *classifier_common_args(args),
                    "--no-codebert",
                    "--json-out",
                    str(repo_dir / "classifier_no_codebert.json"),
                ],
                repo_dir / "classifier_no_codebert.log",
            )

    #
    # Final run summary
    #

    with open(run_dir / "codebert_usage_summary.json", "w", encoding="utf-8") as f:
        json.dump(codebert_usage, f, indent=2)

    with open(run_dir / "regression_results_summary.json", "w", encoding="utf-8") as f:
        json.dump(regression_summaries, f, indent=2)

    if args.create_latex_table:
        latex_table = create_regression_latex_table(regression_summaries)
        latex_path = run_dir / "regression_results_table.tex"
        latex_path.write_text(latex_table, encoding="utf-8")

    print()
    print("=" * 80)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 80)
    print()
    print(f"Results written to: {run_dir}")
    print()

    print_regression_table(regression_summaries)

    if args.create_latex_table:
        print(f"LaTeX regression table written to: {run_dir / 'regression_results_table.tex'}")
        print()

    print("CodeBERT usage summary:")
    for repo, status in codebert_usage.items():
        used = "YES" if status["used_codebert"] else "NO"
        reason = status["embedding_status"]["reason"]
        print(f"  {repo:20s} CodeBERT used: {used:3s} ({reason})")

    print()


if __name__ == "__main__":
    main()
