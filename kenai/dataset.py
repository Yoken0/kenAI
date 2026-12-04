"""Turn a large corpus into BPE token files for training.

Input is one or more FineWeb-Edu Parquet files (one document per row) or
plain .txt/.md files (one document per file). Documents are streamed, so the
corpus can be much larger than memory. The output folder contains:

    meta.json        tokenizer, document and token counts, source, checksums
    train.bin        training token IDs (uint16)
    validation.bin   token IDs of held-out documents (uint16)

The first --validation-docs documents are held out as whole documents
before the tokenizer is trained, so no held-out text is seen by the
tokenizer or the model. An end-of-text token separates documents.
"""

import argparse
import hashlib
from itertools import islice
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


def read_parquet_documents(paths, min_chars: int):
    import pyarrow.parquet as pq

    for path in paths:
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=4096, columns=["text"]):
                for text in batch.column(0).to_pylist():
                    if text and len(text) >= min_chars:
                        yield text


def read_text_documents(paths, min_chars: int):
    files = []
    for path in paths:
        files.extend(sorted(p for p in path.rglob("*") if p.suffix.lower() in {".txt", ".md"}) if path.is_dir() else [path])
    for file in files:
        text = file.read_text(encoding="utf-8").strip()
        if len(text) >= min_chars:
            yield text


def limit_characters(documents, max_chars: int):
    total = 0
    for document in documents:
        if total >= max_chars:
            return
        yield document
        total += len(document)


class Encoder:
    """Encode document batches in parallel and append the IDs to open files."""

    def __init__(self, tokenizer: BPETokenizer, workers: int) -> None:
        self.pool = Pool(workers, _init_worker, (tokenizer.to_dict(),))

    def write(self, documents, stream) -> tuple[int, int, int]:
        """Return (documents, characters, tokens) written."""
        counts = [0, 0, 0]
        started = time.monotonic()
        last_report = started
        while True:
            # A bounded chunk keeps memory flat however large the corpus is.
            chunk = list(islice(documents, 16384))
            if not chunk:
                return tuple(counts)
            batches = [chunk[i:i + 256] for i in range(0, len(chunk), 256)]
            for array in self.pool.imap(_encode_documents, batches, chunksize=4):
                array.tofile(stream)
                counts[2] += len(array)
            counts[0] += len(chunk)
            counts[1] += sum(map(len, chunk))
            if time.monotonic() - last_report > 30:
                last_report = time.monotonic()
                print(f"  {counts[0]:,} documents, {counts[2]:,} tokens, {last_report - started:.0f}s", flush=True)

    def close(self) -> None:
        self.pool.close()
        self.pool.join()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def build(args) -> dict:
    if args.vocab_size > 65536:
        raise ValueError("vocab-size must be at most 65,536 to store tokens as uint16.")
    if args.validation_docs < 1:
        raise ValueError("validation-docs must be at least 1.")
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError(f"{args.out} already contains files; choose a new --out folder.")
    if args.parquet:
        documents = read_parquet_documents(args.parquet, args.min_chars)
        sources = []
        for path in args.parquet:
            source = {"kind": "parquet", "path": str(path)}
            source_file = path.with_suffix(".source.json")
            if source_file.exists():
                source.update(json.loads(source_file.read_text(encoding="utf-8")))
            sources.append(source)
    else:
        documents = read_text_documents(args.text, args.min_chars)
        sources = [{"kind": "text", "path": str(path)} for path in args.text]
    documents = limit_characters(documents, args.max_chars)

    validation_docs = list(islice(documents, args.validation_docs))
    sample, sample_chars = [], 0
    for document in documents:
        sample.append(document)
        sample_chars += len(document)
        if sample_chars >= args.tokenizer_sample_chars:
            break
    if len(validation_docs) < args.validation_docs or not sample:
        raise ValueError("Not enough documents: need the validation documents plus at least one for training.")
    print(f"Held out {len(validation_docs):,} validation documents. Training a {args.vocab_size:,}-token "
          f"BPE vocabulary on {sample_chars:,} training characters", flush=True)
    started = time.monotonic()
    tokenizer = BPETokenizer.train(sample, args.vocab_size, verbose=True)
    print(f"Tokenizer trained in {time.monotonic() - started:.0f}s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    encoder = Encoder(tokenizer, args.workers or max(1, (os.cpu_count() or 2) - 1))
    try:
        with (args.out / "validation.bin").open("wb") as stream:
            validation = encoder.write(iter(validation_docs), stream)
        with (args.out / "train.bin").open("wb") as stream:
            # The tokenizer sample is training text too; write it first, then the rest.
            train = encoder.write((d for part in (sample, documents) for d in part), stream)
    finally:
        encoder.close()
    meta = {
        "format_version": 1,
        "tokenizer": tokenizer.to_dict(),
        "vocab_size": tokenizer.vocab_size,
        "dtype": "uint16",
        "documents": {"train": train[0], "validation": validation[0]},
        "characters": {"train": train[1], "validation": validation[1]},
        "tokens": {"train": train[2], "validation": validation[2]},
        "tokenizer_sample_characters": sample_chars,
        "source": sources[0] if len(sources) == 1 else sources,
        "sha256": {name: file_sha256(args.out / f"{name}.bin") for name in ("train", "validation")},
    }
    (args.out / "meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    ratio = train[1] / max(1, train[2])
    print(f"Wrote {args.out}: {train[2]:,} training tokens from {train[0]:,} documents, "
          f"{validation[2]:,} validation tokens ({ratio:.2f} characters per token)", flush=True)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--parquet", type=Path, nargs="+", help="FineWeb-style Parquet files with a 'text' column")
    source.add_argument("--text", type=Path, nargs="+", help=".txt/.md files or folders; each file is one document")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--max-chars", type=int, default=200_000_000, help="Stop reading documents after about this many characters")
    parser.add_argument("--min-chars", type=int, default=1, help="Skip documents shorter than this")
    parser.add_argument("--validation-docs", type=int, default=1000, help="Hold out this many leading documents for validation")
    parser.add_argument("--tokenizer-sample-chars", type=int, default=30_000_000)
    parser.add_argument("--workers", type=int, help="Processes for encoding (default: CPU count - 1)")
    args = parser.parse_args()
    try:
        build(args)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Dataset error: {exc}\n")


if __name__ == "__main__":
    main()
