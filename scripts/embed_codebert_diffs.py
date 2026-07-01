import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def load_samples(dataset_dir: Path):
    samples_path = dataset_dir / "samples.jsonl"

    if not samples_path.exists():
        raise FileNotFoundError(f"Could not find {samples_path}")

    samples = []
    with samples_path.open(encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))

    return samples


def diff_path_from_sample(dataset_dir: Path, sample: dict) -> Path:
    embedding_path = Path(sample["commit_embedding"])
    filename = embedding_path.name.replace(
        "_commit_embedding.json",
        "_commit.diff",
    )
    return dataset_dir / "commit_diffs" / filename


def output_path_from_sample(dataset_dir: Path, sample: dict) -> Path:
    embedding_path = Path(sample["commit_embedding"])
    filename = embedding_path.name.replace(
        "_commit_embedding.json",
        "_codebert.npy",
    )
    return dataset_dir / "codebert_embeddings" / filename


def read_text(path: Path) -> str:
    if not path.exists():
        return ""

    return path.read_text(encoding="utf-8", errors="replace")


def truncate_diff_by_mb(text: str, max_diff_mb: float):
    if max_diff_mb <= 0:
        return text, False

    max_chars = int(max_diff_mb * 1024 * 1024)

    if len(text) <= max_chars:
        return text, False

    front_chars = max_chars // 2
    back_chars = max_chars - front_chars

    truncated = (
        text[:front_chars]
        + "\n\n--- DIFF TRUNCATED: MIDDLE OMITTED ---\n\n"
        + text[-back_chars:]
    )

    return truncated, True


def embed_text(
    text: str,
    tokenizer,
    model,
    device,
    max_tokens: int = 512,
) -> np.ndarray:
    if not text.strip():
        hidden_size = model.config.hidden_size
        return np.zeros(hidden_size, dtype=np.float32)

    tokenized = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
    )

    token_ids = tokenized["input_ids"]

    if not token_ids:
        hidden_size = model.config.hidden_size
        return np.zeros(hidden_size, dtype=np.float32)

    chunk_size = max_tokens - 2
    chunk_embeddings = []

    for i in range(0, len(token_ids), chunk_size):
        chunk_ids = token_ids[i:i + chunk_size]

        input_ids = [
            tokenizer.bos_token_id,
            *chunk_ids,
            tokenizer.eos_token_id,
        ]

        assert len(input_ids) <= max_tokens

        attention_mask = [1] * len(input_ids)

        input_ids_tensor = torch.tensor(
            [input_ids],
            dtype=torch.long,
            device=device,
        )

        attention_mask_tensor = torch.tensor(
            [attention_mask],
            dtype=torch.long,
            device=device,
        )

        with torch.no_grad():
            outputs = model(
                input_ids=input_ids_tensor,
                attention_mask=attention_mask_tensor,
            )

        cls_embedding = outputs.last_hidden_state[:, 0, :]
        chunk_embeddings.append(cls_embedding.squeeze(0).cpu().numpy())

    return np.mean(chunk_embeddings, axis=0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to dataset directory, e.g. dataset/spring-framework",
    )
    parser.add_argument(
        "--model",
        default="microsoft/codebert-base",
        help="Hugging Face model name or local model path",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum tokens per CodeBERT chunk",
    )
    parser.add_argument(
        "--max-diff-mb",
        type=float,
        default=10.0,
        help=(
            "Maximum diff size in MB before truncation. "
            "Oversized diffs keep the first half and last half. "
            "Use 0 to disable truncation."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N samples, useful for testing",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .npy embeddings",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Only load model/tokenizer from local Hugging Face cache or local path",
    )

    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    out_dir = dataset_dir / "codebert_embeddings"
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = load_samples(dataset_dir)

    if args.limit:
        samples = samples[:args.limit]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Max diff size before truncation: {args.max_diff_mb} MB")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        local_files_only=args.local_files_only,
    )

    tokenizer.model_max_length = 1_000_000_000

    model = AutoModel.from_pretrained(
        args.model,
        local_files_only=args.local_files_only,
    )

    model.to(device)
    model.eval()

    truncated_count = 0
    empty_count = 0
    processed_count = 0

    for sample in tqdm(samples, desc="Embedding diffs"):
        diff_file = diff_path_from_sample(dataset_dir, sample)
        out_file = output_path_from_sample(dataset_dir, sample)

        if out_file.exists() and not args.overwrite:
            continue

        diff_text = read_text(diff_file)

        if not diff_text.strip():
            empty_count += 1

        original_size_mb = len(diff_text.encode("utf-8", errors="replace")) / 1024 / 1024

        diff_text, was_truncated = truncate_diff_by_mb(
            diff_text,
            max_diff_mb=args.max_diff_mb,
        )

        if was_truncated:
            truncated_count += 1
            print(
                f"Truncated {diff_file.name}: "
                f"{original_size_mb:.2f} MB -> {args.max_diff_mb:.2f} MB"
            )

        embedding = embed_text(
            diff_text,
            tokenizer=tokenizer,
            model=model,
            device=device,
            max_tokens=args.max_tokens,
        )

        np.save(out_file, embedding)
        processed_count += 1

    print()
    print(f"Done. Embeddings written to: {out_dir}")
    print(f"Processed embeddings: {processed_count}")
    print(f"Empty diffs: {empty_count}")
    print(f"Truncated diffs: {truncated_count}")


if __name__ == "__main__":
    main()