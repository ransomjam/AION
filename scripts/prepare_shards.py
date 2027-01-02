"""prepare_shards.py — Tokenize corpora into memory-mapped ``.bin`` shards for AION pretraining.

Writes flat ``uint16`` (vocab <= 65535) or ``uint32`` binary shards compatible
with ``scripts/train_aion_chat.py --shards-dir``.

Supports two modes:
1. Local AION project datasets (zero external dependencies):
       python scripts/prepare_shards.py --project aion-01 --out-dir workspace/shards
2. Large-scale open-license streaming datasets on a GPU pod (requires ``datasets``):
       python scripts/prepare_shards.py --project aion-01 --hf-dataset HuggingFaceFW/fineweb-edu \
           --hf-config sample-10BT --max-tokens 3000000000 --out-dir /workspace/shards
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aion.datasets.store import DatasetStore
from aion.tokenizers.store import TokenizerStore
from aion.workspace.store import ProjectStore


def _resolve_chat_tokenizer(project, tokenizer_id: str | None):
    ts = TokenizerStore(project.dir("tokenizers"))
    if tokenizer_id:
        return ts.load(tokenizer_id), ts.open_manifest(tokenizer_id)
    for m in ts.list():
        if "<|eot|>" in m.get("special_tokens", []):
            return ts.load(m["id"]), m
    toks = ts.list()
    if not toks:
        raise RuntimeError("No tokenizer found. Run train_aion_chat.py --stage tokenizer first.")
    return ts.load(toks[0]["id"]), toks[0]


def _write_shards(
    text_iter,
    tokenizer,
    out_dir: Path,
    *,
    tokens_per_shard: int = 50_000_000,
    max_tokens: int | None = None,
    dtype: str = "uint16",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    np_dtype = np.uint16 if dtype == "uint16" else np.uint32
    if dtype == "uint16" and tokenizer.vocab_size > 65535:
        raise ValueError("vocab_size > 65535 requires --dtype uint32")

    buf = np.empty(tokens_per_shard, dtype=np_dtype)
    pos = 0
    shard_idx = 0
    total_tokens = 0
    total_docs = 0
    eos_id = tokenizer.eos_id
    t0 = time.monotonic()

    def _flush(count: int) -> None:
        nonlocal shard_idx
        if count <= 0:
            return
        path = out_dir / f"shard_{shard_idx:05d}.bin"
        buf[:count].tofile(str(path))
        elapsed = max(1e-6, time.monotonic() - t0)
        print(
            f"  wrote {path.name}: {count:,} tokens "
            f"(total={total_tokens:,}, {total_tokens / elapsed:,.0f} tok/s)",
            flush=True,
        )
        shard_idx += 1

    for text in text_iter:
        if not text or not text.strip():
            continue
        ids = tokenizer.encode(text)
        if not ids:
            continue
        ids.append(eos_id)
        arr = np.asarray(ids, dtype=np_dtype)
        total_docs += 1

        offset = 0
        while offset < len(arr):
            if max_tokens is not None and total_tokens >= max_tokens:
                break
            space = tokens_per_shard - pos
            take = min(space, len(arr) - offset)
            if max_tokens is not None:
                take = min(take, max_tokens - total_tokens)
            buf[pos : pos + take] = arr[offset : offset + take]
            pos += take
            offset += take
            total_tokens += take
            if pos >= tokens_per_shard:
                _flush(pos)
                pos = 0
        if max_tokens is not None and total_tokens >= max_tokens:
            break

    if pos > 0:
        _flush(pos)

    return {
        "shards": shard_idx,
        "total_tokens": total_tokens,
        "total_docs": total_docs,
        "out_dir": str(out_dir),
    }


def _interleaved_hf_stream(
    specs: list[str],
    split: str,
    text_field: str,
    *,
    shuffle_seed: int | None = None,
    shuffle_buffer: int = 2000,
):
    """Round-robin stream across one or more ``repo[:config]`` HF datasets."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install HuggingFace datasets first: pip install datasets") from exc

    iters = []
    for idx, spec in enumerate(specs):
        if ":" in spec:
            repo, cfg = spec.split(":", 1)
        else:
            repo, cfg = spec, None
        print(f"  connecting stream: {repo} ({cfg or 'default'})", flush=True)
        ds = load_dataset(repo, cfg, split=split, streaming=True)
        if shuffle_seed is not None:
            ds = ds.shuffle(seed=int(shuffle_seed) + idx * 17, buffer_size=int(shuffle_buffer))
        iters.append(iter(ds))

    active = list(iters)
    while active:
        next_active = []
        for it in active:
            try:
                row = next(it)
            except StopIteration:
                continue
            text = (row.get(text_field) or row.get("content") or "").strip()
            title = (row.get("title") or "").strip()
            if text:
                if title and not text.startswith(title):
                    yield f"{title}\n\n{text}"
                else:
                    yield text
            next_active.append(it)
        active = next_active


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare binary token shards for AION pretraining.")
    parser.add_argument("--project", default="aion-01")
    parser.add_argument("--tokenizer-id", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tokens-per-shard", type=int, default=50_000_000)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--dtype", choices=["uint16", "uint32"], default="uint16")
    parser.add_argument("--hf-dataset", default=None, help="Single HuggingFace dataset repo (streaming)")
    parser.add_argument("--hf-config", default=None)
    parser.add_argument("--hf-mix", nargs="+", default=None,
                        help="Interleave multiple HF datasets as repo:config (e.g. HuggingFaceFW/fineweb-edu:sample-10BT HuggingFaceTB/smollm-corpus:cosmopedia-v2)")
    parser.add_argument("--hf-split", default="train")
    parser.add_argument("--hf-shuffle-seed", type=int, default=None,
                        help="Optional seed to shuffle streaming datasets (e.g. A-Z Wikipedia & fresh FineWeb slices)")
    parser.add_argument("--text-field", default="text")
    args = parser.parse_args()

    project = ProjectStore(ROOT / "workspace").open(args.project)
    tok, tok_m = _resolve_chat_tokenizer(project, args.tokenizer_id)
    print(f"Using tokenizer: {tok_m['id']} (vocab={tok.vocab_size:,})", flush=True)

    if args.hf_mix:
        texts = _interleaved_hf_stream(
            args.hf_mix, args.hf_split, args.text_field, shuffle_seed=args.hf_shuffle_seed
        )
    elif args.hf_dataset:
        spec = f"{args.hf_dataset}:{args.hf_config}" if args.hf_config else args.hf_dataset
        texts = _interleaved_hf_stream(
            [spec], args.hf_split, args.text_field, shuffle_seed=args.hf_shuffle_seed
        )
    else:
        ds_store = DatasetStore(project.data_dir())
        def _local_iter():
            for ds in ds_store.list():
                for _, text in ds.stream():
                    yield text
        texts = _local_iter()

    stats = _write_shards(
        texts,
        tok,
        Path(args.out_dir),
        tokens_per_shard=args.tokens_per_shard,
        max_tokens=args.max_tokens,
        dtype=args.dtype,
    )
    print("Done:", stats)
    sys.stdout.flush()
    sys.stderr.flush()
    if args.hf_dataset or args.hf_mix:
        import os
        os._exit(0)


if __name__ == "__main__":
    main()
