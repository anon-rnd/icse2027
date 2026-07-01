import argparse
import json
from pathlib import Path


METRIC_KEYS = [
    "num_nodes",
    "num_edges",
    "num_cyclic_components",
    "avg_fan_in",
    "avg_fan_out",
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0

    with path.open(encoding="utf-8") as f:
        return sum(1 for _ in f)


def format_int(n: int) -> str:
    return f"{n:,}"


def format_percent(x: float) -> str:
    return f"{x * 100:.1f}\\%"


def format_float(x: float) -> str:
    return f"{x:.2f}"


def metric_vector(metrics: dict) -> dict:
    return {key: metrics.get(key, 0.0) for key in METRIC_KEYS}


def before_metrics_path(dataset_dir: Path, sample: dict) -> Path:
    return dataset_dir / sample["graph_before"].replace(
        "graphs", "metrics"
    ).replace("_graph.json", "_metrics.json")


def make_label(
    delta: dict,
    edge_threshold: int,
    node_threshold: int,
    cyclic_threshold: int,
) -> int:
    return int(
        abs(delta["num_edges"]) >= edge_threshold
        or abs(delta["num_nodes"]) >= node_threshold
        or abs(delta["num_cyclic_components"]) >= cyclic_threshold
    )


def count_commit_diffs(dataset_dir: Path) -> int:
    diff_dir = dataset_dir / "commit_diffs"

    if not diff_dir.exists():
        return 0

    return sum(1 for path in diff_dir.glob("*") if path.is_file())


def count_empty_commit_diffs(dataset_dir: Path) -> int:
    diff_dir = dataset_dir / "commit_diffs"

    if not diff_dir.exists():
        return 0

    return sum(
        1
        for path in diff_dir.glob("*")
        if path.is_file() and path.stat().st_size == 0
    )


def largest_diff_mb(dataset_dir: Path) -> float:
    diff_dir = dataset_dir / "commit_diffs"

    if not diff_dir.exists():
        return 0.0

    sizes = [
        path.stat().st_size
        for path in diff_dir.glob("*")
        if path.is_file()
    ]

    if not sizes:
        return 0.0

    return max(sizes) / 1024 / 1024


def compute_positive_ratios(
    dataset_dir: Path,
    edge_threshold: int,
    node_threshold: int,
    cyclic_threshold: int,
    train_ratio: float,
    validation_ratio: float,
):
    samples_path = dataset_dir / "samples.jsonl"

    labels = []

    if not samples_path.exists():
        return 0.0, 0.0

    with samples_path.open(encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)

            before = metric_vector(load_json(before_metrics_path(dataset_dir, sample)))
            after = metric_vector(load_json(dataset_dir / sample["target_metrics"]))

            delta = {
                key: after[key] - before[key]
                for key in before.keys()
            }

            labels.append(
                make_label(
                    delta,
                    edge_threshold=edge_threshold,
                    node_threshold=node_threshold,
                    cyclic_threshold=cyclic_threshold,
                )
            )

    n = len(labels)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + validation_ratio))

    labels_test = labels[val_end:]

    positive_ratio_all = sum(labels) / max(1, len(labels))
    positive_ratio_test = sum(labels_test) / max(1, len(labels_test))

    return positive_ratio_all, positive_ratio_test


def collect_stats(
    dataset_root: Path,
    repos: list[str],
    edge_threshold: int,
    node_threshold: int,
    cyclic_threshold: int,
    train_ratio: float,
    validation_ratio: float,
):
    stats = {}

    for repo in repos:
        dataset_dir = dataset_root / repo

        total_commits = count_commit_diffs(dataset_dir)
        empty_commits = count_empty_commit_diffs(dataset_dir)
        empty_ratio = empty_commits / max(1, total_commits)

        samples = count_lines(dataset_dir / "samples.jsonl")

        train_end = int(samples * train_ratio)
        val_end = int(samples * (train_ratio + validation_ratio))

        train = train_end
        validation = val_end - train_end
        test = samples - val_end

        positive_ratio_all, positive_ratio_test = compute_positive_ratios(
            dataset_dir=dataset_dir,
            edge_threshold=edge_threshold,
            node_threshold=node_threshold,
            cyclic_threshold=cyclic_threshold,
            train_ratio=train_ratio,
            validation_ratio=validation_ratio,
        )

        stats[repo] = {
            "total_commits": total_commits,
            "empty_commits": empty_commits,
            "empty_ratio": empty_ratio,
            "largest_diff_mb": largest_diff_mb(dataset_dir),
            "samples": samples,
            "train": train,
            "validation": validation,
            "test": test,
            "positive_ratio_all": positive_ratio_all,
            "positive_ratio_test": positive_ratio_test,
        }

    return stats


def rows():
    return [
        ("Total commits", "total_commits", "int"),
        ("Empty commits", "empty_commits", "int"),
        ("Empty commits (\\%)", "empty_ratio", "percent"),
        ("Largest diff (MB)", "largest_diff_mb", "float"),
        ("Samples", "samples", "int"),
        ("Train", "train", "int"),
        ("Validation", "validation", "int"),
        ("Test", "test", "int"),
        ("Positive ratio, all", "positive_ratio_all", "percent"),
        ("Positive ratio, test", "positive_ratio_test", "percent"),
    ]


def format_value(value, kind: str) -> str:
    if kind == "int":
        return format_int(int(value))
    if kind == "percent":
        return format_percent(float(value))
    if kind == "float":
        return format_float(float(value))

    return str(value)


def print_text_table(stats: dict):
    repos = list(stats.keys())

    print("Dataset statistics")
    print()

    header = ["Metric"] + repos
    widths = [max(len(h), 22) for h in header]

    for label, key, kind in rows():
        widths[0] = max(widths[0], len(label))
        for i, repo in enumerate(repos, start=1):
            value_str = format_value(stats[repo][key], kind)
            widths[i] = max(widths[i], len(value_str))

    print(" | ".join(h.ljust(widths[i]) for i, h in enumerate(header)))
    print("-+-".join("-" * w for w in widths))

    for label, key, kind in rows():
        values = [label.ljust(widths[0])]
        for i, repo in enumerate(repos, start=1):
            value_str = format_value(stats[repo][key], kind)
            values.append(value_str.rjust(widths[i]))
        print(" | ".join(values))


def repo_label(repo: str) -> str:
    labels = {
        "spring-framework": "Spring",
        "junit-framework": "JUnit",
        "maven": "Maven",
        "jenkins": "Jenkins",
        "ghidra": "Ghidra",
    }

    return labels.get(repo, repo.replace("-", " ").title())


def generate_latex(stats: dict) -> str:
    repos = list(stats.keys())
    col_spec = "l" + "r" * len(repos)

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{TODO}")
    lines.append(r"\label{tab:TODO}")
    lines.append(rf"\begin{{tabular}}{{{col_spec}}}")
    lines.append(" & " + " & ".join(repo_label(repo) for repo in repos) + r" \\")

    for label, key, kind in rows():
        values = [
            format_value(stats[repo][key], kind)
            for repo in repos
        ]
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
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument(
        "--generate-latex",
        action="store_true",
        help="Print LaTeX table instead of plain text table.",
    )

    args = parser.parse_args()

    stats = collect_stats(
        dataset_root=Path(args.dataset_root),
        repos=args.repos,
        edge_threshold=args.edge_threshold,
        node_threshold=args.node_threshold,
        cyclic_threshold=args.cyclic_threshold,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
    )

    if args.generate_latex:
        print(generate_latex(stats))
    else:
        print_text_table(stats)


if __name__ == "__main__":
    main()