import argparse
import json
from pathlib import Path


METRIC_FEATURES = [
    "num_nodes",
    "num_edges",
    "num_cyclic_components",
    "avg_fan_in",
    "avg_fan_out",
]


REPO_LABELS = {
    "spring-framework": "Spring",
    "junit-framework": "JUnit",
    "maven": "Maven",
    "jenkins": "Jenkins",
    "ghidra": "Ghidra",
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def metric_vector(metrics: dict) -> dict:
    return {key: metrics.get(key, 0.0) for key in METRIC_FEATURES}


def before_metrics_path(dataset_dir: Path, sample: dict) -> Path:
    return dataset_dir / sample["graph_before"].replace(
        "graphs", "metrics"
    ).replace("_graph.json", "_metrics.json")


def diff_path(dataset_dir: Path, sample: dict) -> Path:
    embedding_path = Path(sample["commit_embedding"])
    filename = embedding_path.name.replace(
        "_commit_embedding.json",
        "_commit.diff",
    )
    return dataset_dir / "commit_diffs" / filename


def make_label(delta: dict, edge_threshold: int, node_threshold: int, cyclic_threshold: int) -> int:
    return int(
        abs(delta["num_edges"]) >= edge_threshold
        or abs(delta["num_nodes"]) >= node_threshold
        or abs(delta["num_cyclic_components"]) >= cyclic_threshold
    )


def safe_ratio(num: int, den: int) -> float:
    return 0.0 if den == 0 else num / den


def format_int(n: int) -> str:
    return f"{n:,}"


def format_percent(x: float) -> str:
    return f"{x * 100:.1f}\\%"


def repo_label(repo_name: str) -> str:
    return REPO_LABELS.get(repo_name, repo_name.replace("-", " ").title())


def analyze_repo(dataset_dir: Path, edge_threshold: int, node_threshold: int, cyclic_threshold: int) -> dict:
    samples_path = dataset_dir / "samples.jsonl"

    if not samples_path.exists():
        raise FileNotFoundError(f"Could not find {samples_path}")

    counts = {
        "empty_impact_0": 0,
        "empty_impact_1": 0,
        "nonempty_impact_0": 0,
        "nonempty_impact_1": 0,
        "missing_diff": 0,
        "total": 0,
    }

    empty_positive_examples = []

    with samples_path.open(encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)
            counts["total"] += 1

            before = metric_vector(load_json(before_metrics_path(dataset_dir, sample)))
            after = metric_vector(load_json(dataset_dir / sample["target_metrics"]))

            delta = {key: after[key] - before[key] for key in before.keys()}

            label = make_label(
                delta,
                edge_threshold=edge_threshold,
                node_threshold=node_threshold,
                cyclic_threshold=cyclic_threshold,
            )

            dpath = diff_path(dataset_dir, sample)

            if not dpath.exists():
                counts["missing_diff"] += 1
                is_empty = True
            else:
                is_empty = dpath.stat().st_size == 0

            if is_empty and label == 0:
                counts["empty_impact_0"] += 1
            elif is_empty and label == 1:
                counts["empty_impact_1"] += 1

                if len(empty_positive_examples) < 20:
                    empty_positive_examples.append({
                        "diff_file": str(dpath),
                        "target_metrics": sample["target_metrics"],
                        "delta_num_nodes": delta["num_nodes"],
                        "delta_num_edges": delta["num_edges"],
                        "delta_num_cyclic_components": delta["num_cyclic_components"],
                        "delta_avg_fan_in": delta["avg_fan_in"],
                        "delta_avg_fan_out": delta["avg_fan_out"],
                    })

            elif not is_empty and label == 0:
                counts["nonempty_impact_0"] += 1
            elif not is_empty and label == 1:
                counts["nonempty_impact_1"] += 1

    empty_total = counts["empty_impact_0"] + counts["empty_impact_1"]
    nonempty_total = counts["nonempty_impact_0"] + counts["nonempty_impact_1"]
    positive_total = counts["empty_impact_1"] + counts["nonempty_impact_1"]

    return {
        "dataset": str(dataset_dir),
        "repo": dataset_dir.name,
        "label_definition": {
            "edge_threshold": edge_threshold,
            "node_threshold": node_threshold,
            "cyclic_threshold": cyclic_threshold,
        },
        "total_samples": counts["total"],
        "missing_diff": counts["missing_diff"],
        "empty_total": empty_total,
        "nonempty_total": nonempty_total,
        "empty_ratio": safe_ratio(empty_total, counts["total"]),
        "positive_total": positive_total,
        "positive_ratio": safe_ratio(positive_total, counts["total"]),
        "empty_impact_0": counts["empty_impact_0"],
        "empty_impact_1": counts["empty_impact_1"],
        "nonempty_impact_0": counts["nonempty_impact_0"],
        "nonempty_impact_1": counts["nonempty_impact_1"],
        "positive_rate_empty": safe_ratio(counts["empty_impact_1"], empty_total),
        "positive_rate_nonempty": safe_ratio(counts["nonempty_impact_1"], nonempty_total),
        "empty_positive_share_of_all_positives": safe_ratio(
            counts["empty_impact_1"],
            positive_total,
        ),
        "empty_positive_examples": empty_positive_examples,
    }


def print_report(results: list[dict]):
    for r in results:
        print()
        print("=" * 80)
        print(repo_label(r["repo"]))
        print("=" * 80)
        print(f"Total samples:                 {format_int(r['total_samples'])}")
        print(f"Missing diff files:            {format_int(r['missing_diff'])}")
        print(f"Empty diffs:                   {format_int(r['empty_total'])} ({format_percent(r['empty_ratio'])})")
        print(f"Non-empty diffs:               {format_int(r['nonempty_total'])}")
        print(f"Positive labels:               {format_int(r['positive_total'])} ({format_percent(r['positive_ratio'])})")
        print()
        print("2x2 table:")
        print("                    Impact=0    Impact=1")
        print(f"Empty diff       {r['empty_impact_0']:10d} {r['empty_impact_1']:10d}")
        print(f"Non-empty diff   {r['nonempty_impact_0']:10d} {r['nonempty_impact_1']:10d}")
        print()
        print(f"P(impact | empty diff):        {format_percent(r['positive_rate_empty'])}")
        print(f"P(impact | non-empty diff):    {format_percent(r['positive_rate_nonempty'])}")
        print(f"Share of positives with empty diff: {format_percent(r['empty_positive_share_of_all_positives'])}")


def generate_latex(results: list[dict]) -> str:
    col_spec = "l" + "r" * len(results)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{TODO}",
        r"\label{tab:TODO}",
        rf"\begin{{tabular}}{{{col_spec}}}",
    ]

    lines.append(" & " + " & ".join(repo_label(r["repo"]) for r in results) + r" \\")

    rows = [
        ("Empty diffs", "empty_total", "int"),
        ("Empty diffs (\\%)", "empty_ratio", "percent"),
        ("Impact rate, empty", "positive_rate_empty", "percent"),
        ("Impact rate, non-empty", "positive_rate_nonempty", "percent"),
        ("Positive labels from empty diffs", "empty_positive_share_of_all_positives", "percent"),
    ]

    for label, key, kind in rows:
        values = []
        for r in results:
            if kind == "int":
                values.append(format_int(r[key]))
            elif kind == "percent":
                values.append(format_percent(r[key]))
            else:
                values.append(str(r[key]))

        lines.append(label + " & " + " & ".join(values) + r" \\")

    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        default="dataset",
        help="Root directory containing repository dataset folders.",
    )
    parser.add_argument(
        "--repos",
        nargs="+",
        required=True,
        help="Repository dataset folder names, e.g. spring-framework junit-framework maven",
    )
    parser.add_argument("--edge-threshold", type=int, default=10)
    parser.add_argument("--node-threshold", type=int, default=2)
    parser.add_argument("--cyclic-threshold", type=int, default=1)
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write JSON output.",
    )
    parser.add_argument(
        "--generate-latex",
        action="store_true",
        help="Print LaTeX table instead of text report.",
    )

    args = parser.parse_args()

    results = []

    for repo in args.repos:
        dataset_dir = Path(args.dataset_root) / repo
        results.append(
            analyze_repo(
                dataset_dir=dataset_dir,
                edge_threshold=args.edge_threshold,
                node_threshold=args.node_threshold,
                cyclic_threshold=args.cyclic_threshold,
            )
        )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"JSON written to: {out_path}")

    if args.generate_latex:
        print(generate_latex(results))
    else:
        print_report(results)


if __name__ == "__main__":
    main()