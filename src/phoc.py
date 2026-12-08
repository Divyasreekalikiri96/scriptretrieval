"""Stage 2: Improved PHOC descriptor with unigrams (levels 1-5) and level-2 bigrams."""

from collections import Counter
from dataclasses import dataclass, asdict
import json
import os
import string
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


DEFAULT_CHARACTERS: Tuple[str, ...] = tuple(
    string.ascii_lowercase + string.digits + '!"#&\'()*+,-./:;?'
)


@dataclass
class PHOCConfig:
    """Serializable PHOC vocabulary and pyramid configuration."""

    characters: List[str]
    bigrams: List[str]
    unigram_levels: Tuple[int, ...] = (1, 2, 3, 4, 5)
    bigram_levels: Tuple[int, ...] = (2,)
    overlap_threshold: float = 0.5

    @property
    def unigram_dim(self) -> int:
        return sum(self.unigram_levels) * len(self.characters)

    @property
    def bigram_dim(self) -> int:
        return sum(self.bigram_levels) * len(self.bigrams)

    @property
    def total_dim(self) -> int:
        return self.unigram_dim + self.bigram_dim

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
        return path

    @classmethod
    def load(cls, path: str) -> "PHOCConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["unigram_levels"] = tuple(data["unigram_levels"])
        data["bigram_levels"] = tuple(data["bigram_levels"])
        return cls(**data)


def normalize_word_for_phoc(word: str) -> str:
    """Normalize transcription string for PHOC encoding (lowercase, no internal spaces)."""
    return "".join(str(word).strip().lower().split())


def build_phoc_config(
    train_transcriptions: Iterable[str],
    num_bigrams: int = 50,
    unigram_levels: Sequence[int] = (1, 2, 3, 4, 5),
    bigram_levels: Sequence[int] = (2,),
    overlap_threshold: float = 0.5,
    base_characters: Sequence[str] = DEFAULT_CHARACTERS,
) -> PHOCConfig:
    """Construct PHOC vocabulary and top-N bigrams strictly from training transcriptions."""
    char_set = set(base_characters)
    bigram_counts: Counter = Counter()

    for raw in train_transcriptions:
        word = normalize_word_for_phoc(raw)
        if not word:
            continue
        for ch in word:
            char_set.add(ch)
        if len(word) >= 2 and any(c.isalnum() for c in word):
            for i in range(len(word) - 1):
                bg = word[i : i + 2]
                if bg.isalnum():
                    bigram_counts[bg] += 1

    # Keep deterministic ordering: base_characters first, then any extra observed chars
    extra_chars = sorted(char_set - set(base_characters))
    characters = list(base_characters) + extra_chars

    top_bigrams = [bg for bg, _ in bigram_counts.most_common(num_bigrams)]
    return PHOCConfig(
        characters=characters,
        bigrams=top_bigrams,
        unigram_levels=tuple(unigram_levels),
        bigram_levels=tuple(bigram_levels),
        overlap_threshold=float(overlap_threshold),
    )


def generate_phoc(word: str, config: PHOCConfig) -> np.ndarray:
    """Compute the binary PHOC descriptor (unigrams + level-2 bigrams) for a single word."""
    norm = normalize_word_for_phoc(word)
    vec = np.zeros(config.total_dim, dtype=np.uint8)
    n = len(norm)
    if n == 0:
        return vec

    char_to_idx: Dict[str, int] = {ch: idx for idx, ch in enumerate(config.characters)}
    num_chars = len(config.characters)
    eps = 1e-9

    offset = 0
    for level in config.unigram_levels:
        for region in range(level):
            reg_start = region / level
            reg_end = (region + 1) / level
            for pos, ch in enumerate(norm):
                c_idx = char_to_idx.get(ch)
                if c_idx is None:
                    continue
                c_start = pos / n
                c_end = (pos + 1) / n
                overlap = min(c_end, reg_end) - max(c_start, reg_start)
                if overlap >= config.overlap_threshold * (1.0 / n) - eps:
                    vec[offset + c_idx] = 1
            offset += num_chars

    if config.bigrams and n >= 2:
        bg_to_idx: Dict[str, int] = {bg: idx for idx, bg in enumerate(config.bigrams)}
        num_bg = len(config.bigrams)
        for level in config.bigram_levels:
            for region in range(level):
                reg_start = region / level
                reg_end = (region + 1) / level
                for pos in range(n - 1):
                    bg = norm[pos : pos + 2]
                    b_idx = bg_to_idx.get(bg)
                    if b_idx is None:
                        continue
                    b_start = pos / n
                    b_end = (pos + 2) / n
                    overlap = min(b_end, reg_end) - max(b_start, reg_start)
                    if overlap >= config.overlap_threshold * (2.0 / n) - eps:
                        vec[offset + b_idx] = 1
                offset += num_bg

    return vec


def encode_words(words: Iterable[str], config: PHOCConfig) -> np.ndarray:
    """Encode a sequence of words into a (N, total_dim) uint8 PHOC matrix using memoization."""
    cache: Dict[str, np.ndarray] = {}
    rows: List[np.ndarray] = []
    for raw in words:
        key = normalize_word_for_phoc(raw)
        vec = cache.get(key)
        if vec is None:
            vec = generate_phoc(key, config)
            cache[key] = vec
        rows.append(vec)
    if not rows:
        return np.zeros((0, config.total_dim), dtype=np.uint8)
    return np.vstack(rows)


def build_or_load_phoc_databases(
    train_words: Sequence[str],
    val_words: Sequence[str],
    test_words: Sequence[str],
    features_dir: str,
    num_bigrams: int = 50,
    force: bool = False,
) -> Tuple[PHOCConfig, np.ndarray, np.ndarray, np.ndarray]:
    """Generate or load cached train/val/test PHOC matrices and config from Drive."""
    os.makedirs(features_dir, exist_ok=True)
    cfg_path = os.path.join(features_dir, "phoc_config.json")
    train_path = os.path.join(features_dir, "train_phoc.npy")
    val_path = os.path.join(features_dir, "val_phoc.npy")
    test_path = os.path.join(features_dir, "test_phoc.npy")

    if (
        not force
        and os.path.isfile(cfg_path)
        and os.path.isfile(train_path)
        and os.path.isfile(val_path)
        and os.path.isfile(test_path)
    ):
        config = PHOCConfig.load(cfg_path)
        train_phoc = np.load(train_path)
        val_phoc = np.load(val_path)
        test_phoc = np.load(test_path)
        if (
            len(train_phoc) == len(train_words)
            and len(val_phoc) == len(val_words)
            and len(test_phoc) == len(test_words)
            and train_phoc.shape[1] == config.total_dim
        ):
            return config, train_phoc, val_phoc, test_phoc

    config = build_phoc_config(train_words, num_bigrams=num_bigrams)
    config.save(cfg_path)

    train_phoc = encode_words(train_words, config)
    val_phoc = encode_words(val_words, config)
    test_phoc = encode_words(test_words, config)

    np.save(train_path, train_phoc)
    np.save(val_path, val_phoc)
    np.save(test_path, test_phoc)

    return config, train_phoc, val_phoc, test_phoc
