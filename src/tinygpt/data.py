"""WikiText provenance, byte BPE and non-overlapping next-token windows."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import tempfile
import unicodedata
import zlib

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
import torch
from torch.utils.data import Dataset

from .config import positive, read_json
from .evidence import json_write, sha256

SPECIAL = ("<pad>", "<bos>", "<eos>", "<unk>")
PAD, BOS, EOS, UNK = range(len(SPECIAL))
SPLITS = ("train", "validation", "test")


def adjacent_merge(tokens: tuple[str, ...], pair: tuple[str, str]):
    combined = []
    i = 0
    while i < len(tokens):
        if tokens[i:i + 2] == pair:
            combined.append("".join(pair))
            i += 2
        else:
            combined.append(tokens[i])
            i += 1
    return tuple(combined)


def small_bpe(corpus: list[str], steps: int):
    """Pedagogical, character-level BPE. Corpus items are independent words."""
    positive("steps", steps, minimum=0)
    forms = Counter(tuple(word) for word in corpus)
    merges = []
    for _ in range(steps):
        frequencies = Counter()
        for symbols, occurrences in forms.items():
            for pair in zip(symbols, symbols[1:]):
                frequencies[pair] += occurrences
        if not frequencies:
            break
        pair = min(frequencies, key=lambda p: (-frequencies[p], p))
        merges.append(pair)
        revised = Counter()
        for symbols, occurrences in forms.items():
            revised[adjacent_merge(symbols, pair)] += occurrences
        forms = revised
    return merges


def small_encode(text: str, merges):
    tokens = tuple(text)
    ranks = {pair: index for index, pair in enumerate(merges)}
    while True:
        applicable = [pair for pair in zip(tokens, tokens[1:]) if pair in ranks]
        if not applicable:
            return tokens
        tokens = adjacent_merge(tokens, min(applicable, key=ranks.__getitem__))


def train_tokenizer(documents, vocab_size):
    positive("vocab_size", vocab_size, minimum=260)
    tokenizer = Tokenizer(models.BPE(unk_token=SPECIAL[UNK]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=list(SPECIAL),
                                  initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),
                                  show_progress=False)
    tokenizer.train_from_iterator(documents, trainer=trainer)
    return tokenizer


def load_tokenizer(path: Path, expected_sha: str | None = None):
    if expected_sha and sha256(path) != expected_sha:
        raise ValueError("tokenizer SHA256 mismatch")
    tokenizer = Tokenizer.from_file(str(path))
    if tuple(tokenizer.token_to_id(token) for token in SPECIAL) != (PAD, BOS, EOS, UNK):
        raise ValueError("tokenizer special token IDs mismatch")
    return tokenizer


def encode(tokenizer, text):
    if any(token in text for token in SPECIAL):
        raise ValueError("text contains a reserved control token")
    return tokenizer.encode(text, add_special_tokens=False).ids


def corpus_paths(raw: Path, spec_path: Path):
    spec = read_json(spec_path)
    paths = {}
    for split in SPLITS:
        file = raw / f"{split}-00000-of-00001.parquet"
        expected = spec["files"][split]
        if file.stat().st_size != expected["bytes"] or sha256(file) != expected["sha256"]:
            raise ValueError(f"pinned upstream identity mismatch for {split}")
        paths[split] = file
    return spec, paths


def articles(lines):
    """Retain official article boundaries. Nested section headings stay in the article."""
    current_title = None
    current_lines = []
    for line in lines:
        stripped = line.strip()
        inner = stripped[2:-2].strip() if stripped.startswith("= ") and stripped.endswith(" =") else ""
        if inner and not inner.startswith("=") and not inner.endswith("="):
            if current_title is not None:
                yield current_title, "\n".join(current_lines).strip()
            current_title, current_lines = inner, [line.rstrip("\n")]
        elif current_title is not None:
            current_lines.append(line.rstrip("\r\n"))
        elif stripped:
            raise ValueError("nonempty material before the first top-level WikiText heading")
    if current_title is not None:
        yield current_title, "\n".join(current_lines).strip()


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def shingle_sketch(text, size=96):
    words = re.findall(r"\w+", normalized(text))
    hashes = {zlib.crc32(" ".join(words[i:i + 5]).encode("utf-8")) for i in range(len(words) - 4)}
    return frozenset(sorted(hashes)[:size])


def verify_isolation(catalog):
    largest = 0.0
    comparisons = 0
    for index, split in enumerate(SPLITS):
        for other in SPLITS[index + 1:]:
            for row, sketch in catalog[split]:
                for previous, previous_sketch in catalog[other]:
                    if row["title_key"] == previous["title_key"] or row["normalized_sha256"] == previous["normalized_sha256"]:
                        raise ValueError(f"cross-split exact article duplicate: {split}/{other}")
                    union = sorted(sketch | previous_sketch)[:96]
                    score = sum(h in sketch and h in previous_sketch for h in union) / len(union) if union else 0.0
                    largest = max(largest, score)
                    comparisons += 1
                    if score >= 0.65:
                        raise ValueError(f"cross-split possible near duplicate: {split}/{other}, estimate {score:.3f}")
    return {"algorithm": "bottom-96 CRC32 of normalized 5-word shingles", "reject_at": 0.65,
            "cross_split_pairs": comparisons, "max_estimated_jaccard": largest}


def prepare(raw: Path, spec_path: Path, output: Path, vocab_size=4096):
    import pyarrow.parquet as pq

    spec, paths = corpus_paths(raw, spec_path)
    if output.exists():
        raise FileExistsError(output)
    documents = {}
    catalogs = {}
    for split, source in paths.items():
        rows = pq.read_table(source, columns=["text"])["text"].to_pylist()
        documents[split] = list(articles(rows))
        if not documents[split]:
            raise ValueError(f"empty split: {split}")
        catalogs[split] = [
            ({"title_key": hashlib.sha256(normalized(title).encode()).hexdigest(),
              "normalized_sha256": hashlib.sha256(normalized(doc).encode()).hexdigest(),
              "bytes": len(doc.encode("utf-8"))}, shingle_sketch(doc))
            for title, doc in documents[split]
        ]
    duplicate_check = verify_isolation(catalogs)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    tokenizer = train_tokenizer((doc for _, doc in documents["train"]), vocab_size)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"{output.name}.pending-", dir=output.parent))
    tokenizer.save(str(staging / "tokenizer.json"))
    metrics = {}
    for split, docs in documents.items():
        encoded = [[BOS, *encode(tokenizer, doc), EOS] for _, doc in docs]
        offsets = np.cumsum([0, *(len(tokens) for tokens in encoded)], dtype=np.int64)
        np.save(staging / f"{split}.tokens.npy", np.fromiter(
            (token for doc in encoded for token in doc), dtype=np.int32, count=int(offsets[-1])))
        np.save(staging / f"{split}.offsets.npy", offsets)
        metrics[split] = {"documents": len(docs), "bytes": sum(row["bytes"] for row, _ in catalogs[split]),
                          "tokens_including_boundaries": int(offsets[-1]),
                          "articles": [dict(row, tokens=len(ids)) for (row, _), ids in zip(catalogs[split], encoded)]}
    result = {"schema": 1, "corpus": spec, "source_manifest_sha256": sha256(spec_path),
              "tokenizer": {"target_vocab_size": vocab_size, "actual_vocab_size": tokenizer.get_vocab_size(),
                            "special_ids": dict(zip(SPECIAL, range(len(SPECIAL))))},
              "cross_split_check": duplicate_check, "splits": metrics,
              "files": {f.name: sha256(f) for f in sorted(staging.iterdir())}}
    json_write(staging / "manifest.json", result)
    staging.rename(output)
    return result


@dataclass(frozen=True)
class DataIdentity:
    manifest_sha256: str
    tokenizer_sha256: str
    vocab_size: int


def identity(path: Path, *, verify=True):
    manifest = read_json(path / "manifest.json")
    if manifest["schema"] != 1:
        raise ValueError("unknown prepared data schema")
    if verify:
        expected_names = {"tokenizer.json", *(f"{s}.{t}.npy" for s in SPLITS for t in ("tokens", "offsets"))}
        if set(manifest["files"]) != expected_names:
            raise ValueError("unexpected prepared data manifest members")
        for name, digest in manifest["files"].items():
            if sha256(path / name) != digest:
                raise ValueError(f"prepared data digest mismatch: {name}")
    return DataIdentity(sha256(path / "manifest.json"), manifest["files"]["tokenizer.json"],
                        manifest["tokenizer"]["actual_vocab_size"])


class TokenWindows(Dataset):
    def __init__(self, flat, offsets, width):
        positive("width", width)
        if offsets.ndim != 1 or flat.ndim != 1 or len(offsets) < 2 or (
            offsets[0] != 0 or offsets[-1] != len(flat) or np.any(np.diff(offsets) <= 1)
        ):
            raise ValueError("invalid document boundaries")
        targets = np.diff(offsets) - 1
        self.flat = flat
        self.width = width
        self.starts = np.concatenate([start + np.arange(count) * width
                                      for start, count in zip(offsets, targets // width)])
        self.total_targets = int(targets.sum())
        self.dropped_targets = int((targets % width).sum())

    @classmethod
    def load(cls, root, split, width):
        if split not in SPLITS:
            raise ValueError("unknown corpus split")
        return cls(np.load(root / f"{split}.tokens.npy", mmap_mode="r", allow_pickle=False),
                   np.load(root / f"{split}.offsets.npy", allow_pickle=False), width)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = self.starts[index]
        sample = torch.from_numpy(self.flat[start:start + self.width + 1].astype(np.int64))
        return sample[:-1], sample[1:]
