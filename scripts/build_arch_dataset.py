import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import networkx as nx
from tqdm import tqdm


PACKAGE_RE = re.compile(r"^\s*package\s+([\w.]+)\s*;", re.MULTILINE)
IMPORT_RE = re.compile(r"^\s*import\s+(?:static\s+)?([\w.]+)(?:\.\*)?\s*;", re.MULTILINE)


def run(cmd, cwd=None):
    return subprocess.check_output(
        cmd,
        cwd=cwd,
        encoding="utf-8",
        errors="replace",
    ).strip()


def clone_or_open(repo_url: str, workdir: Path) -> Path:
    repo_dir = workdir / "repo"
    if repo_dir.exists():
        return repo_dir

    run(["git", "clone", repo_url, str(repo_dir)])
    return repo_dir


def git_ref_exists(repo_dir: Path, ref: str) -> bool:
    try:
        subprocess.check_output(
            ["git", "rev-parse", "--verify", ref],
            cwd=repo_dir,
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
        )
        return True
    except subprocess.CalledProcessError:
        return False


def resolve_history_ref(repo_dir: Path, ref: str | None) -> str:
    if ref:
        return ref

    # Important:
    # Existing _work/repo directories are often left in a detached HEAD state
    # after dataset construction. Using HEAD in that case can accidentally
    # rebuild only a prefix of the history. Prefer the remote default branch.
    if git_ref_exists(repo_dir, "origin/HEAD"):
        return "origin/HEAD"

    return "HEAD"


def get_commits(
    repo_dir: Path,
    max_commits=None,
    first_parent: bool = True,
    ref: str | None = None,
):
    history_ref = resolve_history_ref(repo_dir, ref)

    cmd = ["git", "rev-list", "--reverse"]

    if first_parent:
        cmd.append("--first-parent")

    cmd.append(history_ref)

    commits = run(cmd, cwd=repo_dir).splitlines()

    if max_commits:
        # Oldest N commits on the selected history path.
        commits = commits[:max_commits]

    return commits, history_ref


def get_parents(repo_dir: Path, commit: str) -> list[str]:
    parents = run(
        ["git", "show", "--no-patch", "--pretty=%P", commit],
        cwd=repo_dir,
    )
    if not parents:
        return []
    return parents.split()


def get_first_parent(repo_dir: Path, commit: str) -> str | None:
    parents = get_parents(repo_dir, commit)
    if not parents:
        return None
    return parents[0]


def checkout(repo_dir: Path, commit: str):
    # Important for long-running history extraction:
    # Some checkouts can leave modified/generated/binary/ignored files behind.
    run(["git", "reset", "--hard", "-q"], cwd=repo_dir)
    run(["git", "clean", "-fdxq"], cwd=repo_dir)
    run(["git", "checkout", "-f", "-q", commit], cwd=repo_dir)
    run(["git", "reset", "--hard", "-q"], cwd=repo_dir)
    run(["git", "clean", "-fdxq"], cwd=repo_dir)


def get_commit_diff(repo_dir: Path, commit: str, java_only: bool = False) -> str:
    first_parent = get_first_parent(repo_dir, commit)

    if first_parent is None:
        # Root commit. There is no parent, so fall back to git show.
        cmd = ["git", "show", "--format=", "--unified=3", commit]
    else:
        # Important:
        # For first-parent history, the action represented by a sample is the
        # change from the first parent to the commit. This is also meaningful
        # for merge commits, where plain `git show` may hide the useful diff.
        cmd = ["git", "diff", "--unified=3", first_parent, commit]

    if java_only:
        cmd += ["--", "*.java"]

    try:
        return subprocess.check_output(
            cmd,
            cwd=repo_dir,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.CalledProcessError:
        return ""


def find_java_files(repo_dir: Path):
    ignored = {".git", "target", "build", ".gradle", "out"}

    for path in repo_dir.rglob("*.java"):
        if any(part in ignored for part in path.parts):
            continue
        yield path


def package_prefix(import_name: str, known_packages: set[str]) -> str | None:
    parts = import_name.split(".")
    candidates = [".".join(parts[:i]) for i in range(len(parts), 0, -1)]

    for cand in candidates:
        if cand in known_packages:
            return cand

    return None


def extract_package_graph(repo_dir: Path) -> dict:
    files = []

    for java_file in find_java_files(repo_dir):
        try:
            text = java_file.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        package_match = PACKAGE_RE.search(text)
        if not package_match:
            continue

        package = package_match.group(1)
        imports = IMPORT_RE.findall(text)

        files.append({
            "path": str(java_file.relative_to(repo_dir)),
            "package": package,
            "imports": imports,
            "loc": len(text.splitlines()),
        })

    known_packages = {f["package"] for f in files}

    package_stats = {
        pkg: {"num_files": 0, "loc": 0}
        for pkg in known_packages
    }

    edge_weights = {}

    for f in files:
        src_pkg = f["package"]
        package_stats[src_pkg]["num_files"] += 1
        package_stats[src_pkg]["loc"] += f["loc"]

        for imp in f["imports"]:
            tgt_pkg = package_prefix(imp, known_packages)

            if tgt_pkg is None:
                continue

            if tgt_pkg == src_pkg:
                continue

            key = (src_pkg, tgt_pkg)
            edge_weights[key] = edge_weights.get(key, 0) + 1

    nodes = [
        {
            "id": pkg,
            "type": "package",
            "num_files": package_stats[pkg]["num_files"],
            "loc": package_stats[pkg]["loc"],
        }
        for pkg in sorted(known_packages)
    ]

    edges = [
        {
            "source": src,
            "target": tgt,
            "type": "import",
            "weight": weight,
        }
        for (src, tgt), weight in sorted(edge_weights.items())
    ]

    return {
        "nodes": nodes,
        "edges": edges,
    }


def canonical_graph(graph: dict) -> dict:
    return {
        "nodes": sorted(graph["nodes"], key=lambda n: n["id"]),
        "edges": sorted(
            graph["edges"],
            key=lambda e: (e["source"], e["target"], e.get("type", "")),
        ),
    }


def graph_hash(graph: dict) -> str:
    payload = json.dumps(canonical_graph(graph), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def graph_to_nx(graph: dict) -> nx.DiGraph:
    g = nx.DiGraph()

    for node in graph["nodes"]:
        g.add_node(node["id"], **node)

    for edge in graph["edges"]:
        g.add_edge(edge["source"], edge["target"], **edge)

    return g


def compute_metrics(graph: dict) -> dict:
    g = graph_to_nx(graph)

    fan_out = dict(g.out_degree())
    fan_in = dict(g.in_degree())

    # Scalable cycle signal:
    # Do not enumerate all simple cycles. That can explode in memory.
    sccs = list(nx.strongly_connected_components(g))
    cyclic_components = [sorted(list(c)) for c in sccs if len(c) > 1]

    node_metrics = {}
    for node in g.nodes:
        ca = fan_in.get(node, 0)
        ce = fan_out.get(node, 0)
        instability = ce / (ca + ce) if (ca + ce) > 0 else 0.0

        node_metrics[node] = {
            "afferent_coupling_ca": ca,
            "efferent_coupling_ce": ce,
            "instability": instability,
        }

    return {
        "num_nodes": g.number_of_nodes(),
        "num_edges": g.number_of_edges(),
        "num_cyclic_components": len(cyclic_components),
        "cyclic_components": cyclic_components[:100],
        "avg_fan_in": sum(fan_in.values()) / max(1, len(fan_in)),
        "avg_fan_out": sum(fan_out.values()) / max(1, len(fan_out)),
        "node_metrics": node_metrics,
    }


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def append_jsonl(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(data) + "\n")


def maybe_embed_diff(diff_text: str):
    return {
        "diff_chars": len(diff_text),
        "diff_lines": len(diff_text.splitlines()),
        "added_lines": sum(
            1 for line in diff_text.splitlines()
            if line.startswith("+") and not line.startswith("+++")
        ),
        "removed_lines": sum(
            1 for line in diff_text.splitlines()
            if line.startswith("-") and not line.startswith("---")
        ),
    }


def load_progress(progress_file: Path):
    if not progress_file.exists():
        return None
    return json.loads(progress_file.read_text(encoding="utf-8"))


def save_progress(
    progress_file: Path,
    commit_index: int,
    commit_sha: str,
    snapshot_id: int,
    sample_id: int,
    last_graph_hash: str | None,
    last_snapshot_id: int | None,
    history_ref: str,
    first_parent: bool,
):
    write_json(progress_file, {
        "last_commit_index": commit_index,
        "last_commit_sha": commit_sha,
        "snapshot_id": snapshot_id,
        "sample_id": sample_id,
        "last_graph_hash": last_graph_hash,
        "last_snapshot_id": last_snapshot_id,
        "history_ref": history_ref,
        "first_parent": first_parent,
    })


def initialize_output_files(
    commits_path: Path,
    snapshots_path: Path,
    samples_path: Path,
    progress_file: Path,
    resume: bool,
):
    if resume:
        return

    for p in [commits_path, snapshots_path, samples_path, progress_file]:
        if p.exists():
            p.unlink()


def build_dataset(
    repo_url: str,
    out_dir: Path,
    max_commits=None,
    java_diff_only: bool = False,
    resume: bool = False,
    ref: str | None = None,
    first_parent: bool = True,
):
    workdir = out_dir / "_work"
    repo_dir = clone_or_open(repo_url, workdir)

    graphs_dir = out_dir / "graphs"
    metrics_dir = out_dir / "metrics"
    diffs_dir = out_dir / "commit_diffs"
    embeddings_dir = out_dir / "commit_embeddings"

    commits_path = out_dir / "commits.jsonl"
    snapshots_path = out_dir / "snapshots.jsonl"
    samples_path = out_dir / "samples.jsonl"
    progress_file = out_dir / "progress.json"
    dataset_config_file = out_dir / "dataset_config.json"

    initialize_output_files(
        commits_path=commits_path,
        snapshots_path=snapshots_path,
        samples_path=samples_path,
        progress_file=progress_file,
        resume=resume,
    )

    commits, history_ref = get_commits(
        repo_dir,
        max_commits=max_commits,
        first_parent=first_parent,
        ref=ref,
    )

    if not resume:
        write_json(dataset_config_file, {
            "repo_url": repo_url,
            "history_ref": history_ref,
            "first_parent": first_parent,
            "max_commits": max_commits,
            "java_diff_only": java_diff_only,
            "num_commits_selected": len(commits),
        })

    start_index = 0
    last_graph_hash = None
    last_snapshot_id = None
    snapshot_id = 0
    sample_id = 0

    if resume:
        progress = load_progress(progress_file)

        if progress is None:
            print("Resume requested, but no progress.json found. Starting from scratch.")
        else:
            last_commit_index = progress["last_commit_index"]
            last_commit_sha = progress["last_commit_sha"]

            if last_commit_index >= len(commits):
                print("Progress file indicates all commits were already processed.")
                return

            if commits[last_commit_index] != last_commit_sha:
                raise RuntimeError(
                    "progress.json does not match current commit list. "
                    "This can happen if --max-commits, --ref, --full-history, "
                    "or the repo history changed."
                )

            start_index = last_commit_index + 1
            snapshot_id = progress["snapshot_id"]
            sample_id = progress["sample_id"]
            last_graph_hash = progress["last_graph_hash"]
            last_snapshot_id = progress["last_snapshot_id"]

            print(f"Resuming from commit index {start_index}/{len(commits)}")
            print(f"Last snapshot id: {snapshot_id}")
            print(f"Last sample id: {sample_id}")

    print(f"History ref: {history_ref}")
    print(f"First-parent history: {first_parent}")
    print(f"Selected commits: {len(commits)}")

    commits_to_process = commits[start_index:]

    for offset, commit in enumerate(
        tqdm(commits_to_process, desc="Processing commits", initial=start_index, total=len(commits))
    ):
        commit_index = start_index + offset
        parents = get_parents(repo_dir, commit)
        first_parent_sha = parents[0] if parents else None

        checkout(repo_dir, commit)

        graph = canonical_graph(extract_package_graph(repo_dir))
        h = graph_hash(graph)

        architecture_changed = h != last_graph_hash

        commit_row = {
            "commit_index": commit_index,
            "commit_sha": commit,
            "parent_shas": parents,
            "first_parent_sha": first_parent_sha,
            "graph_hash": h,
            "architecture_changed": architecture_changed,
            "snapshot_id": last_snapshot_id,
        }

        if architecture_changed:
            snapshot_id += 1

            graph_file = graphs_dir / f"{snapshot_id:06d}_graph.json"
            metrics_file = metrics_dir / f"{snapshot_id:06d}_metrics.json"
            diff_file = diffs_dir / f"{snapshot_id:06d}_commit.diff"
            embedding_file = embeddings_dir / f"{snapshot_id:06d}_commit_embedding.json"

            diff_text = get_commit_diff(
                repo_dir,
                commit,
                java_only=java_diff_only,
            )

            diff_file.parent.mkdir(parents=True, exist_ok=True)
            diff_file.write_text(diff_text, encoding="utf-8", errors="replace")

            diff_embedding = maybe_embed_diff(diff_text)

            write_json(graph_file, {
                "snapshot_id": snapshot_id,
                "commit_sha": commit,
                "parent_shas": parents,
                "first_parent_sha": first_parent_sha,
                "graph_hash": h,
                **graph,
            })

            write_json(metrics_file, compute_metrics(graph))
            write_json(embedding_file, diff_embedding)

            snapshot_row = {
                "snapshot_id": snapshot_id,
                "commit_sha": commit,
                "parent_shas": parents,
                "first_parent_sha": first_parent_sha,
                "graph_hash": h,
                "graph_file": str(graph_file.relative_to(out_dir)),
                "metrics_file": str(metrics_file.relative_to(out_dir)),
                "commit_diff_file": str(diff_file.relative_to(out_dir)),
                "commit_embedding_file": str(embedding_file.relative_to(out_dir)),
            }

            append_jsonl(snapshots_path, snapshot_row)

            if last_snapshot_id is not None:
                sample_id += 1
                sample_row = {
                    "sample_id": sample_id,
                    "before_snapshot_id": last_snapshot_id,
                    "after_snapshot_id": snapshot_id,
                    "action_commit_sha": commit,
                    "action_parent_sha": first_parent_sha,
                    "action_parent_shas": parents,
                    "graph_before": f"graphs/{last_snapshot_id:06d}_graph.json",
                    "graph_after": f"graphs/{snapshot_id:06d}_graph.json",
                    "commit_embedding": str(embedding_file.relative_to(out_dir)),
                    "target_metrics": str(metrics_file.relative_to(out_dir)),
                }
                append_jsonl(samples_path, sample_row)

            last_graph_hash = h
            last_snapshot_id = snapshot_id
            commit_row["snapshot_id"] = snapshot_id

        append_jsonl(commits_path, commit_row)

        save_progress(
            progress_file=progress_file,
            commit_index=commit_index,
            commit_sha=commit,
            snapshot_id=snapshot_id,
            sample_id=sample_id,
            last_graph_hash=last_graph_hash,
            last_snapshot_id=last_snapshot_id,
            history_ref=history_ref,
            first_parent=first_parent,
        )

    print()
    print(f"Processed commits: {len(commits)}")
    print(f"Architecture snapshots: {snapshot_id}")
    print(f"Training samples: {sample_id}")
    print(f"Done. Dataset written to: {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-commits", type=int, default=None)
    parser.add_argument(
        "--ref",
        default=None,
        help=(
            "Git ref to analyze. Defaults to origin/HEAD if available, "
            "otherwise HEAD."
        ),
    )
    parser.add_argument(
        "--full-history",
        action="store_true",
        help=(
            "Use full reverse rev-list history instead of first-parent history. "
            "Not recommended for the main experiments because adjacent commits "
            "need not be parent-child transitions."
        ),
    )
    parser.add_argument(
        "--java-diff-only",
        action="store_true",
        help="Only include Java file changes in stored commit diffs.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from progress.json instead of starting from scratch.",
    )

    args = parser.parse_args()

    build_dataset(
        repo_url=args.repo,
        out_dir=Path(args.out),
        max_commits=args.max_commits,
        java_diff_only=args.java_diff_only,
        resume=args.resume,
        ref=args.ref,
        first_parent=not args.full_history,
    )


if __name__ == "__main__":
    main()