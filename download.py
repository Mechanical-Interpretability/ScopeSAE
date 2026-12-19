"""Prepare the configured HF snapshot and ordered train/eval shards."""

from __future__ import annotations
import hashlib
import io
import json
import os
import random
import tarfile
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import Iterable, Iterator, Optional
from itertools import chain
from src.config import resolve, ROOT, DATASETS

MAX_WORDS = 512
# Set the FineWeb evaluation fraction from a 36,622 to 1,220 train/eval batch ratio.
FINEWEB_FRACTION = 1220 / (36622 + 1220)


def word_chunks(text: str, max_words: int = MAX_WORDS) -> Iterator[str]:
    words = text.split()
    for start in range(0, len(words), max_words):
        chunk = " ".join(words[start : start + max_words])
        if chunk:
            yield chunk


def text_digest(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).digest()


def choose_split(text: str, eval_fraction: float) -> str:
    value = int.from_bytes(text_digest(text)[:8], "big")
    threshold = int(eval_fraction * (1 << 64))
    return "eval" if value < threshold else "train"


def extract_text(example) -> Optional[str]:
    if isinstance(example, str):
        return example
    if not isinstance(example, dict):
        return None
    for key in ("text", "content"):
        value = example.get(key)
        if isinstance(value, str) and value:
            return value
    value = example.get("json")
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return value
        return extract_text(parsed)
    if isinstance(value, dict):
        return extract_text(value)
    return None


def iter_texts(dataset: Iterable) -> Iterator[str]:
    for example in dataset:
        text = extract_text(example)
        if text:
            yield text


def iter_jsonl_lines(lines: Iterable[str], source_name: str) -> Iterator[str]:
    for line_no, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            print(f"[WARN] skipping invalid JSON in {source_name}:{line_no}")
            continue
        text = extract_text(obj)
        if text:
            yield text


def iter_openwebtext2_tar(tar_path: str) -> Iterator[str]:
    with tarfile.open(tar_path, mode="r|*") as tar:
        for member in tar:
            if not member.isfile():
                continue
            stream = tar.extractfile(member)
            if stream is None:
                continue
            print(f"[READ] {member.name}")
            if member.name.endswith(".zst"):
                try:
                    import zstandard as zstd
                except ImportError as exc:
                    raise ImportError(
                        "OpenWebText2 tar fallback needs zstandard. Install project requirements first."
                    ) from exc
                dctx = zstd.ZstdDecompressor()
                with dctx.stream_reader(stream) as reader:
                    text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
                    yield from iter_jsonl_lines(text_stream, member.name)
            else:
                text_stream = (line.decode("utf-8", errors="replace") for line in stream)
                yield from iter_jsonl_lines(text_stream, member.name)


def corpus(name, revision):
    from datasets import load_dataset

    repo_id = DATASETS[name]
    if name == "openwebtext":
        ds = load_dataset(repo_id, revision=revision, split="train")
        parts = ds.train_test_split(test_size=0.01, seed=42)
        for split, key in (("train", "train"), ("eval", "test")):
            for text in iter_texts(parts[key]):
                yield split, text
    elif name == "fineweb":
        stream = load_dataset(
            repo_id, "sample-10BT", split="train", streaming=True, revision=revision
        )
        for row in stream.shuffle(seed=42, buffer_size=50000):
            text = row.get("text")
            if isinstance(text, str) and text.strip():
                for chunk in word_chunks(text):
                    yield choose_split(text, FINEWEB_FRACTION), chunk
    else:
        HF_TOKEN = os.environ.get("HF_TOKEN")
        try:
            streaming_ds = load_dataset(
                repo_id, split="train", streaming=True, revision=revision, token=HF_TOKEN
            )
            streaming_iter = iter(streaming_ds)
            probed_texts = []
            for _ in range(3):
                try:
                    example = next(streaming_iter)
                except StopIteration:
                    break
                text = extract_text(example)
                if text:
                    probed_texts.append(text)
            if not probed_texts:
                raise ValueError("streaming rows did not expose a usable text field")
            texts = chain(probed_texts, iter_texts(streaming_iter))
        except Exception as exc:
            print(f"[INFO] streaming failed, falling back to tar/jsonl.zst: {exc}")
            from huggingface_hub import hf_hub_download

            tar_path = hf_hub_download(
                repo_id=repo_id,
                filename="openwebtext2.jsonl.zst.tar",
                repo_type="dataset",
                revision=revision,
                token=HF_TOKEN,
            )
            texts = iter_openwebtext2_tar(tar_path)
        rng = random.Random(42)
        for text in texts:
            yield ("eval" if rng.random() < 0.01 else "train"), text


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def materialize(rows, root, cfg):
    targets = {k: getattr(cfg, k + "_steps") * cfg.batch_size for k in ("train", "eval")}
    counts = dict.fromkeys(targets, 0)
    docs = dict.fromkeys(targets, 0)
    streams = {}
    with ExitStack() as stack:
        for split, text in rows:
            if not cfg.full_dataset and counts[split] >= targets[split]:
                continue
            if docs[split] % 50000 == 0:
                if split in streams:
                    streams[split].close()
                folder = root / split
                folder.mkdir(exist_ok=True)
                path = folder / f"shard_{docs[split]//50000:05d}.jsonl"
                streams[split] = stack.enter_context(path.open("x", encoding="utf-8"))
            streams[split].write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            counts[split] += (len(text.split()) + cfg.max_length - 1) // cfg.max_length
            docs[split] += 1
            if not cfg.full_dataset and all(counts[k] >= targets[k] for k in targets):
                break
    if any(counts[k] < targets[k] for k in targets):
        raise ValueError(f"Insufficient chunks: {counts}, required {targets}")
    return {
        "chunks": counts,
        "documents": docs,
        "length": cfg.max_length,
        "seed": 42,
        "full": cfg.full_dataset,
        "files": {str(f.relative_to(root)): digest(f) for f in root.glob("*/*.jsonl")},
    }


def parse_conversation(conv_text: str):
    conv_text = conv_text.strip()
    if not conv_text:
        return []
    turns = []
    for part in conv_text.split("Human:"):
        part = part.strip()
        if not part or "Assistant:" not in part:
            continue
        human_part, assistant_part = part.split("Assistant:", 1)
        turns.append(
            {
                "Human": human_part.strip(),
                "Assistant": assistant_part.strip(),
            }
        )
    return turns


def prepare_hh(root):
    from datasets import load_dataset
    from huggingface_hub import HfApi

    repo = "Anthropic/hh-rlhf"
    revision = HfApi().dataset_info(repo).sha
    ds = load_dataset(repo, revision=revision)
    text_tmp = root / "text.jsonl"
    conv_tmp = root / "conversation.json"
    conversations = {}
    index = 1

    with open(text_tmp, "w", encoding="utf-8") as ftext:
        for split_name in ds.keys():
            for example in ds[split_name]:
                chosen_turns = parse_conversation(example.get("chosen", ""))
                rejected_turns = parse_conversation(example.get("rejected", ""))
                num_turns = min(len(chosen_turns), len(rejected_turns))
                if num_turns == 0:
                    continue

                conv_list = []
                combined_lines = []
                for i in range(num_turns):
                    human = chosen_turns[i]["Human"]
                    chosen = chosen_turns[i]["Assistant"]
                    rejected = rejected_turns[i]["Assistant"]
                    conv_list.append(
                        {
                            "Human": human,
                            "chosen": chosen,
                            "rejected": rejected,
                        }
                    )
                    combined_lines.append(f"Human: {human}")
                    combined_lines.append(f"Assistant: {chosen}")
                    if chosen != rejected:
                        combined_lines.append(f"Assistant: {rejected}")

                conversations[str(index)] = conv_list
                ftext.write(
                    json.dumps({"text": "\n".join(combined_lines)}, ensure_ascii=False) + "\n"
                )
                index += 1

                if index > 1000:
                    break
            if index > 1000:
                break

    with open(conv_tmp, "w", encoding="utf-8") as f:
        json.dump(conversations, f, ensure_ascii=False, indent=2)

    (root / "manifest.json").write_text(
        json.dumps(
            dict(
                repo=repo,
                revision=revision,
                conversations=len(conversations),
                files={p.name: digest(p) for p in [conv_tmp, text_tmp]},
            ),
            indent=2,
        )
    )


def verify_model(path, cfg):
    from transformers import AutoTokenizer

    config = path / "config.json"
    if not config.is_file():
        raise FileNotFoundError(f"Check local model config: {config}")
    meta = json.loads(config.read_text())
    if (meta.get("hidden_size"), meta.get("num_hidden_layers")) != (cfg.hidden_size, cfg.n_layers):
        raise ValueError("Model dimensions do not match --language_model")
    for index in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        if (path / index).is_file():
            files = set(json.loads((path / index).read_text())["weight_map"].values())
            if not files or any(not (path / f).is_file() for f in files):
                raise FileNotFoundError(f"Missing weight shards in {path}")
            break
    else:
        if not any((path / f).is_file() for f in ("model.safetensors", "pytorch_model.bin")):
            raise FileNotFoundError(f"Missing model weights in {path}")
    AutoTokenizer.from_pretrained(path, local_files_only=True)


def prepare(cfg):
    from src.data import check_data

    if cfg.data_path:
        root = Path(cfg.data_path)
        if cfg.dataset == "hh-rlhf":
            if not (root / "conversation.json").is_file():
                raise FileNotFoundError(root / "conversation.json")
        else:
            check_data(cfg, root, ("train", "eval"))
        return root
    root = ROOT / "datasets" / cfg.dataset
    root.parent.mkdir(parents=True, exist_ok=True)
    meta = root / "manifest.json"
    if root.exists():
        if not meta.is_file():
            raise FileExistsError(f"{root} is unmanaged. Set data_path or move it aside.")
        old = json.loads(meta.read_text())
        if cfg.dataset == "hh-rlhf":
            if not (root / "conversation.json").is_file() or old["files"] != {
                f.name: digest(f) for f in [root / "conversation.json", root / "text.jsonl"]
            }:
                raise ValueError(f"Modified HH-RLHF files in {root}")
            return root
        files = {str(f.relative_to(root)): digest(f) for f in root.glob("*/*.jsonl")}
        if files != old["files"]:
            raise ValueError(f"Modified dataset in {root}. Move it aside before preparing again.")
        try:
            check_data(cfg, root, ("train", "eval"))
            if old["full"] or not cfg.full_dataset:
                return root
        except ValueError:
            pass
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        prepared = Path(tmp) / "ready"
        prepared.mkdir()
        if cfg.dataset == "hh-rlhf":
            prepare_hh(prepared)
        else:
            from huggingface_hub import HfApi

            repo = DATASETS[cfg.dataset]
            revision = old["revision"] if root.exists() else HfApi().dataset_info(repo).sha
            manifest = materialize(corpus(cfg.dataset, revision), prepared, cfg)
            rule = {
                "openwebtext": "train_test_split 0.01",
                "openwebtext2": "random per document 0.01",
                "fineweb": "sample-10BT shuffle 50000 then document SHA256, fraction 1220/37842, chunks of 512 words",
            }
            manifest.update(
                repo=repo,
                revision=revision,
                split_rule=rule[cfg.dataset],
                train_steps=cfg.train_steps,
                eval_steps=cfg.eval_steps,
                batch_size=cfg.batch_size,
                shard_rows=50000,
            )
            (prepared / "manifest.json").write_text(json.dumps(manifest, indent=2))
        if root.exists():
            # Keep the old managed version intact if the new one cannot be installed.
            backup = root.with_name(root.name + ".previous")
            if backup.exists():
                raise FileExistsError(f"Move {backup} before rebuilding")
            root.rename(backup)
            try:
                prepared.rename(root)
            except BaseException:
                backup.rename(root)
                raise
            print(f"Previous version kept at {backup}")
        else:
            prepared.rename(root)
    return root


def main():
    cfg = resolve(download=True)
    existing = prepare(cfg) if cfg.data_path else None
    if cfg.dataset != "hh-rlhf":
        if cfg.model_path:
            path = Path(cfg.model_path)
        else:
            from huggingface_hub import snapshot_download

            path = snapshot_download(
                cfg.repo_id,
                allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"],
            )
        verify_model(Path(path), cfg)
        print("Model:", path)
    print("Data:", existing or prepare(cfg))


if __name__ == "__main__":
    main()
