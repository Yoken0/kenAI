"""Turn a large corpus into BPE token files for training.

Input is either a FineWeb-Edu Parquet file (one document per row) or plain
.txt/.md files (one document per file). The output folder contains:

    meta.json        tokenizer, document and token counts, source, checksums
    train.bin        training token IDs (uint16)
    validation.bin   token IDs of held-out documents (uint16)

Validation documents are whole documents set aside before the tokenizer is
trained, so no held-out text is seen by the tokenizer or the model. An
end-of-text token separates documents.
"""

import argparse
import hashlib
import json
from multiprocessing import Pool
import os
from pathlib import Path
import time

import numpy as np

from .bpe import BPETokenizer

_worker_tokenizer: BPETokenizer | None = None


def _init_worker(tokenizer_data):
    global _worker_tokenizer
    _worker_tokenizer = BPETokenizer.from_dict(tokenizer_data)


def _encode_documents(documents):
    ids = []
    for document in documents:
        ids.extend(_worker_tokenizer.encode(document))
        ids.append(_worker_tokenizer.end_of_text_id)
    return np.asarray(ids, dtype=np.uint16)


def read_parquet_documents(path: Path, max_chars: int, min_chars: int):
    import pyarrow.parquet as pq

    total = 0
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=4096, columns=["text"]):
            for text in batch.column(0).to_pylist():
                if not text or len(text) < min_chars:
                    continue
                yield text
                total += len(text)
                if total >= max_chars:
                    return


def read_text_documents(paths, max_chars: int, min_chars: int):
    files = []
    for path in paths:
        files.extend(sorted(p for p in path.rglob("*") if p.suffix.lower() in {".txt", ".md"}) if path.is_dir() else [path])
    total = 0
    for file in files:
        text = file.read_text(encoding="utf-8").strip()
        if len(text) < min_chars:
            continue
        yield text
        total += len(text)
        if total >= max_chars:
            return


def encode_to_file(documents, tokenizer, path: Path, workers: int, label: str) -> int:
    batches = [documents[i:i + 256] for i in range(0, len(documents), 256)]
    count = 0
    started = time.monotonic()
    with path.open("wb") as stream, Pool(workers, _init_worker, (tokenizer.to_dict(),)) as pool:
        for done, array in enumerate(pool.imap(_encode_documents, batches, chunksize=4), 1):
            array.tofile(stream)
            count += len(array)
            if done % 200 == 0 or done == len(batches):
                print(f"  {label}: {done:,}/{len(batches):,} batches, {count:,} tokens, {time.monotonic() - started:.0f}s", flush=True)
    return count


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def build(args) -> dict:
    if args.vocab_size > 65536:
        raise ValueError("vocab-size must be at most 65,536 to store tokens as uint16.")
    if not 0 < args.validation_fraction < 0.5:
        raise ValueError("validation-fraction must be between 0 and 0.5.")
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError(f"{args.out} already contains files; choose a new --out folder.")
    if args.parquet:
        documents = list(read_parquet_documents(args.parquet, args.max_chars, args.min_chars))
        source = {"kind": "parquet", "path": str(args.parquet)}
        source_file = args.parquet.with_suffix(".source.json")
        if source_file.exists():
            source.update(json.loads(source_file.read_text(encoding="utf-8")))
    else:
        documents = list(read_text_documents(args.text, args.max_chars, args.min_chars))
        source = {"kind": "text", "paths": [str(p) for p in args.text]}
    if len(documents) < 2:
        raise ValueError("Need at least two documents (one for training, one for validation).")
    held_out = max(1, int(len(documents) * args.validation_fraction))
    train_docs, validation_docs = documents[:-held_out], documents[-held_out:]
    characters = sum(map(len, documents))
    print(f"Documents: {len(documents):,} ({characters:,} characters) | validation documents: {held_out:,}", flush=True)

    sample, sample_chars = [], 0
    for document in train_docs:
        if sample_chars >= args.tokenizer_sample_chars:
            break
        sample.append(document)
        sample_chars += len(document)
    print(f"Training a {args.vocab_size:,}-token BPE vocabulary on {sample_chars:,} training characters", flush=True)
    started = time.monotonic()
    tokenizer = BPETokenizer.train(sample, args.vocab_size, verbose=True)
    print(f"Tokenizer trained in {time.monotonic() - started:.0f}s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    counts = {
        "train": encode_to_file(train_docs, tokenizer, args.out / "train.bin", workers, "train"),
        "validation": encode_to_file(validation_docs, tokenizer, args.out / "validation.bin", workers, "validation"),
    }
    meta = {
        "format_version": 1,
        "tokenizer": tokenizer.to_dict(),
        "vocab_size": tokenizer.vocab_size,
        "dtype": "uint16",
        "documents": {"train": len(train_docs), "validation": len(validation_docs)},
        "characters": {"train": sum(map(len, train_docs)), "validation": sum(map(len, validation_docs))},
        "tokens": counts,
        "tokenizer_sample_characters": sample_chars,
        "source": source,
        "sha256": {name: file_sha256(args.out / f"{name}.bin") for name in counts},
    }
    (args.out / "meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    ratio = meta["characters"]["train"] / max(1, counts["train"])
    print(f"Wrote {args.out}: {counts['train']:,} training tokens, {counts['validation']:,} validation tokens ({ratio:.2f} characters per token)", flush=True)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--parquet", type=Path, help="FineWeb-style Parquet file with a 'text' column")
    source.add_argument("--text", type=Path, nargs="+", help=".txt/.md files or folders; each file is one document")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--max-chars", type=int, default=200_000_000, help="Stop reading documents after about this many characters")
    parser.add_argument("--min-chars", type=int, default=1, help="Skip documents shorter than this")
    parser.add_argument("--validation-fraction", type=float, default=0.005)
    parser.add_argument("--tokenizer-sample-chars", type=int, default=30_000_000)
    parser.add_argument("--workers", type=int, help="Processes for encoding (default: CPU count - 1)")
    args = parser.parse_args()
    try:
        build(args)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Dataset error: {exc}\n")


if __name__ == "__main__":
    main()
