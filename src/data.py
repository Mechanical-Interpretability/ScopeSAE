"""Ordered JSONL word chunks. Index only the requested prefix; never load external pickle caches."""

from __future__ import annotations
import json
from pathlib import Path
from functools import lru_cache
from typing import Tuple
import torch
from torch.utils.data import Dataset, DataLoader


def _files(folder):
    paths = sorted(Path(folder).resolve().glob("*.jsonl"))
    if not paths:
        raise FileNotFoundError(
            f"No JSONL shards in {folder}. Prepare the selected dataset with download.py."
        )
    return tuple((str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in paths)


@lru_cache(maxsize=4)
def _index(files, keyword, length, limit):
    offsets = []
    for name, _, _ in files:
        with open(name, "rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                try:
                    obj = json.loads(line.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict) or not isinstance(obj.get(keyword), str):
                    continue
                words = obj[keyword].split()
                for start in range(0, len(words), length):
                    offsets.append((name, offset, start))
                    if limit and len(offsets) >= limit:
                        return offsets
    if not offsets or (limit and len(offsets) < limit):
        raise ValueError(
            f"Found {len(offsets)} chunks, need {limit or 1}. Prepare more data or lower the budget."
        )
    return offsets


def check_data(cfg, root, splits):
    for split in splits:
        _index(
            _files(Path(root) / split),
            "text",
            cfg.max_length,
            getattr(cfg, split + "_steps") * cfg.batch_size,
        )


class OpenWebTextDataset(Dataset):
    def __init__(self, folder_path, tokenizer, max_length, keyword="text", limit=None):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.keyword = keyword
        self.index = _index(_files(folder_path), keyword, max_length, limit)
        self._file_handles = {}

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        file_path, offset, word_start = self.index[idx]
        if file_path not in self._file_handles:
            self._file_handles[file_path] = open(file_path, "rb")
        fh = self._file_handles[file_path]
        fh.seek(offset)
        raw = fh.readline()
        obj = json.loads(raw.decode("utf-8", errors="replace").strip())
        words = obj.get(self.keyword, "").split()
        chunk = " ".join(words[word_start : word_start + self.max_length])

        encoded = self.tokenizer(
            chunk,
            return_tensors="pt",
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
        )
        return encoded["input_ids"].squeeze(0), encoded["attention_mask"].squeeze(0)


def create_dataloader(
    folder_path, tokenizer, batch_size, max_length, keyword="text", *, max_steps=None, workers=4
):
    dataset = OpenWebTextDataset(
        folder_path,
        tokenizer,
        max_length,
        keyword,
        limit=max_steps * batch_size if max_steps else None,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=torch.cuda.is_available(),
    )


def loader_for(cfg, tokenizer):
    return create_dataloader(
        cfg.data_path,
        tokenizer,
        cfg.batch_size,
        cfg.max_length,
        max_steps=cfg.max_steps,
        workers=cfg.workers,
    )
