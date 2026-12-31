"""train_aion_chat.py — End-to-end 100% sovereign training CLI for AION Chat models.

Trains a first-party ``AionLM`` (RMSNorm + RoPE + GQA + QK-Norm + SwiGLU) from
random initialization through all stages:
  1. ``tokenizer`` — Train a ByteLevelBPE tokenizer with atomic ``CHAT_SPECIAL_TOKENS``
  2. ``pretrain``  — Causal next-token pretraining (bf16/fp16/fp32 + FlashAttention + DDP)
  3. ``sft``       — Assistant-masked multi-turn Supervised Fine-Tuning
  4. ``dpo``       — Direct Preference Optimization with frozen reference policy

Every trained stage saves directly into ``workspace/projects/<project>/models/``
so you can immediately chat with it in Inference Lab and compare checkpoints
side-by-side in Evaluation Lab!

Examples
--------
Local CPU demo (~2.2M params, runs in ~1-3 minutes, $0):
    python scripts/train_aion_chat.py --preset nano

RunPod 1x RTX 4090 / H100 — AION-0.2 (~155M params, bf16 + FlashAttention):
    python scripts/train_aion_chat.py --preset small --shards-dir /workspace/shards --pretrain-steps 25000

Multi-GPU DDP (8x H100) — AION-1.0 (~500M-1.2B params):
    torchrun --nproc_per_node=8 scripts/train_aion_chat.py --preset base --shards-dir /workspace/shards --pretrain-steps 100000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_chat_corpus
from aion.chat import ChatTemplate, DEFAULT_SYSTEM_PROMPT
from aion.datasets.store import DatasetStore
from aion.engine import (
    AionGenerator,
    AionLM,
    AionModelStore,
    AionPretrainer,
    DPOConfig,
    DPOTrainer,
    PretrainConfig,
    SFTConfig,
    SFTTrainer,
    TokenStream,
    preset_config,
)
from aion.inference.config import GenerationConfig
from aion.tokenizers.bpe import ByteLevelBPETokenizer, CHAT_SPECIAL_TOKENS
from aion.tokenizers.store import TokenizerStore
from aion.workspace.store import ProjectStore

PRESET_DEFAULTS = {
    "nano": {
        "vocab_size": 1024, "context_length": 256, "batch_size": 8,
        "grad_accum": 1, "pretrain_steps": 120, "lr": 1.5e-3,
        "sft_epochs": 6, "sft_lr": 8e-4, "dpo_epochs": 1, "dpo_lr": 2e-5,
    },
    "micro": {
        "vocab_size": 4096, "context_length": 512, "batch_size": 16,
        "grad_accum": 2, "pretrain_steps": 3000, "lr": 6e-4,
        "sft_epochs": 3, "sft_lr": 2e-4, "dpo_epochs": 1, "dpo_lr": 1.5e-5,
    },
    "medium": {
        "vocab_size": 8192, "context_length": 1024, "batch_size": 8,
        "grad_accum": 4, "pretrain_steps": 12000, "lr": 5e-4,
        "sft_epochs": 3, "sft_lr": 1.5e-4, "dpo_epochs": 1, "dpo_lr": 1.2e-5,
    },
    "small": {
        "vocab_size": 16384, "context_length": 2048, "batch_size": 8,
        "grad_accum": 8, "pretrain_steps": 25000, "lr": 4e-4,
        "sft_epochs": 3, "sft_lr": 1e-4, "dpo_epochs": 1, "dpo_lr": 1e-5,
    },
    "base": {
        "vocab_size": 32768, "context_length": 4096, "batch_size": 4,
        "grad_accum": 16, "pretrain_steps": 60000, "lr": 3e-4,
        "sft_epochs": 3, "sft_lr": 5e-5, "dpo_epochs": 1, "dpo_lr": 5e-6,
    },
    "flagship": {
        "vocab_size": 32768, "context_length": 4096, "batch_size": 2,
        "grad_accum": 32, "pretrain_steps": 100000, "lr": 2.5e-4,
        "sft_epochs": 2, "sft_lr": 3e-5, "dpo_epochs": 1, "dpo_lr": 3e-6,
    },
}


def _init_ddp() -> tuple[int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        return rank, world_size
    return 0, 1


def _cleanup_ddp() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _log_progress(frac: float, msg: str) -> None:
    print(f"  [{frac * 100:5.1f}%] {msg}", flush=True)


def _load_or_train_chat_tokenizer(
    project,
    vocab_size: int,
    corpus_texts: list[str],
    *,
    retrain: bool = False,
    preferred_id: str | None = None,
) -> tuple[ByteLevelBPETokenizer, dict]:
    ts = TokenizerStore(project.dir("tokenizers"))
    if not retrain and preferred_id and ts.exists(preferred_id):
        return ts.load(preferred_id), ts.open_manifest(preferred_id)
    if not retrain:
        for m in ts.list():
            specials = m.get("special_tokens", [])
            if "<|assistant|>" in specials and "<|eot|>" in specials and m["vocab_size"] == vocab_size:
                return ts.load(m["id"]), m

    print(f"Training sovereign chat BPE tokenizer (vocab_size={vocab_size:,})...", flush=True)
    # Sample evenly up to 1.2M chars for fast merge discovery
    sample = []
    budget = 1_200_000
    for text in corpus_texts:
        if budget <= 0:
            break
        chunk = text[:min(len(text), 4000, budget)]
        sample.append(chunk)
        budget -= len(chunk)

    tok = ByteLevelBPETokenizer()
    res = tok.train(
        sample,
        vocab_size=vocab_size,
        extra_specials=CHAT_SPECIAL_TOKENS,
    )
    manifest = ts.save(
        tok,
        res,
        name=f"aion-chat-bpe-{vocab_size}",
        description="Sovereign ByteLevelBPE tokenizer with atomic chat/reasoning/tool tokens",
        params={"vocab_size": vocab_size, "chat_tokens": True},
    )
    print(
        f"  Tokenizer saved: {manifest['id']} "
        f"(vocab={tok.vocab_size:,}, compression={res.metrics['compression_ratio']}x, "
        f"time={res.metrics['training_time_s']}s)",
        flush=True,
    )
    return tok, manifest


def _collect_project_texts(project, sft_records: list[dict], max_chars: int = 4_000_000) -> list[str]:
    texts: list[str] = []
    used = 0
    ds_store = DatasetStore(project.data_dir())
    for ds in ds_store.list():
        for _, text in ds.stream():
            if not text.strip():
                continue
            texts.append(text)
            used += len(text)
            if used >= max_chars:
                break
        if used >= max_chars:
            break
    # Include rendered chat dialogues in pretraining mix for small/local runs
    for rec in sft_records:
        rendered = ChatTemplate.render_prompt(rec["messages"], add_generation_prompt=False)
        texts.append(rendered)
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a 100% sovereign AION Chat model.")
    parser.add_argument("--project", default="aion-01")
    parser.add_argument("--preset", choices=sorted(PRESET_DEFAULTS), default="nano")
    parser.add_argument("--name", default=None, help="Display name for saved model")
    parser.add_argument("--stage", choices=["all", "tokenizer", "pretrain", "sft", "dpo"], default="all")
    parser.add_argument("--from-model", default=None, help="Existing model_id to initialize SFT/DPO from")
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--pretrain-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--sft-epochs", type=int, default=None)
    parser.add_argument("--sft-lr", type=float, default=None)
    parser.add_argument("--dpo-epochs", type=int, default=None)
    parser.add_argument("--dpo-lr", type=float, default=None)
    parser.add_argument("--shards-dir", type=str, default=None,
                        help="Optional directory of uint16/uint32 .bin token shards for large-scale pretraining")
    parser.add_argument("--shard-dtype", choices=["uint16", "uint32"], default="uint16")
    parser.add_argument("--skip-build-corpus", action="store_true",
                        help="Use existing exports/aion_sft.jsonl and aion_dpo.jsonl without regenerating")
    parser.add_argument("--checkpoint-dir", type=str, default=None,
                        help="Custom checkpoint directory (e.g. Google Drive or Kaggle Dataset for cross-session resume)")
    parser.add_argument("--retrain-tokenizer", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--grad-checkpoint", action="store_true",
                        help="Enable activation checkpointing (~65% VRAM reduction for 155M-1.2B models)")
    parser.add_argument("--fsdp", action="store_true",
                        help="Enable FSDP optimizer/gradient sharding across multi-GPU runs")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rank, world_size = _init_ddp()
    is_master = rank == 0

    try:
        defaults = PRESET_DEFAULTS[args.preset]
        vocab_size = args.vocab_size or defaults["vocab_size"]
        ctx_len = args.context_length or defaults["context_length"]
        batch_size = args.batch_size or defaults["batch_size"]
        grad_accum = args.grad_accum or defaults["grad_accum"]
        pretrain_steps = args.pretrain_steps or defaults["pretrain_steps"]
        lr = args.lr or defaults["lr"]
        sft_epochs = args.sft_epochs if args.sft_epochs is not None else defaults["sft_epochs"]
        sft_lr = args.sft_lr or defaults["sft_lr"]
        dpo_epochs = args.dpo_epochs if args.dpo_epochs is not None else defaults["dpo_epochs"]
        dpo_lr = args.dpo_lr or defaults["dpo_lr"]
        base_name = args.name or f"AION-{args.preset.capitalize()}-Chat"

        # 1. Ensure project & sovereign chat datasets exist
        if is_master:
            proj_store = ProjectStore(ROOT / "workspace")
            try:
                proj_check = proj_store.open(args.project)
                has_exports = (proj_check.dir("exports") / "aion_sft.jsonl").is_file()
            except Exception:
                has_exports = False
            if not (args.skip_build_corpus and has_exports):
                ds_info = build_chat_corpus.build_chat_datasets(
                    project_name=args.project, seed=args.seed
                )
                print(
                    f"Chat corpus ready: {ds_info['sft_count']} SFT conversations, "
                    f"{ds_info['dpo_count']} DPO preference pairs",
                    flush=True,
                )
            else:
                print("Using existing exports/aion_sft.jsonl & aion_dpo.jsonl (--skip-build-corpus)", flush=True)
        if world_size > 1:
            dist.barrier()

        project = ProjectStore(ROOT / "workspace").open(args.project)
        exp_dir = project.dir("exports")
        sft_raw = [
            json.loads(line)
            for line in (exp_dir / "aion_sft.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        dpo_raw = [
            json.loads(line)
            for line in (exp_dir / "aion_dpo.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        # 2. Tokenizer (prefer exact parent tokenizer when fine-tuning --from-model)
        preferred_tok_id = None
        if args.from_model:
            ms_tmp = AionModelStore(project.dir("models"))
            if ms_tmp.exists(args.from_model):
                preferred_tok_id = ms_tmp.open_manifest(args.from_model).get("tokenizer_id")
        corpus_texts = _collect_project_texts(project, sft_raw)
        if is_master:
            tok, tok_manifest = _load_or_train_chat_tokenizer(
                project,
                vocab_size,
                corpus_texts,
                retrain=args.retrain_tokenizer,
                preferred_id=preferred_tok_id,
            )
        if world_size > 1:
            dist.barrier()
            if not is_master:
                tok, tok_manifest = _load_or_train_chat_tokenizer(
                    project,
                    vocab_size,
                    corpus_texts,
                    retrain=False,
                    preferred_id=preferred_tok_id,
                )
        if args.stage == "tokenizer":
            return

        model_store = AionModelStore(project.dir("models"))
        parent_id = args.from_model

        # Construct or load AionLM
        if parent_id:
            model = model_store.load(parent_id)
            if model.cfg.vocab_size < tok.vocab_size:
                model.resize_vocab(tok.vocab_size, seed=args.seed)
            if is_master:
                print(f"Loaded parent model {parent_id} ({model.param_count():,} params)", flush=True)
        else:
            cfg = preset_config(
                args.preset, vocab_size=tok.vocab_size, max_seq_len=ctx_len
            )
            model = AionLM(cfg, seed=args.seed)
            if is_master:
                print(
                    f"Initialized sovereign AionLM '{args.preset}' from random weights: "
                    f"{model.param_count():,} params (d_model={cfg.d_model}, layers={cfg.n_layers}, "
                    f"heads={cfg.n_heads}, kv_heads={cfg.n_kv_heads}, ctx={cfg.max_seq_len})",
                    flush=True,
                )

        # 3. Stage: Pretraining
        if args.stage in ("all", "pretrain"):
            if is_master:
                print(f"\n── Stage 1: Sovereign Pretraining ({pretrain_steps} steps) ──", flush=True)
            if args.shards_dir:
                shard_paths = sorted(Path(args.shards_dir).glob("*.bin"))
                if not shard_paths:
                    raise FileNotFoundError(f"no .bin shards in {args.shards_dir}")
                val_paths = [shard_paths[-1]] if len(shard_paths) > 1 else shard_paths
                train_paths = shard_paths[:-1] if len(shard_paths) > 1 else shard_paths
                train_stream = TokenStream(
                    train_paths, ctx_len, dtype=args.shard_dtype,
                    seed=args.seed, rank=rank, world_size=world_size,
                )
                val_stream = TokenStream(
                    val_paths, ctx_len, dtype=args.shard_dtype,
                    seed=args.seed + 1, rank=0, world_size=1,
                )
            else:
                all_ids: list[int] = []
                for t in corpus_texts:
                    all_ids.extend(tok.encode(t))
                    all_ids.append(tok.eos_id)
                arr = np.asarray(all_ids, dtype=np.int64)
                split = max(ctx_len + 2, int(len(arr) * 0.92))
                train_arr = arr[:split]
                val_arr = arr[split:] if len(arr) - split > ctx_len + 2 else train_arr
                train_stream = TokenStream(train_arr, ctx_len, seed=args.seed, rank=rank, world_size=world_size)
                val_stream = TokenStream(val_arr, ctx_len, seed=args.seed + 1)

            pre_cfg = PretrainConfig(
                context_length=ctx_len,
                batch_size=batch_size,
                grad_accum_steps=grad_accum,
                max_steps=pretrain_steps,
                learning_rate=lr,
                min_lr=lr / 10.0,
                warmup_steps=max(5, min(200, pretrain_steps // 10)),
                eval_every=max(20, pretrain_steps // 5),
                eval_batches=4,
                checkpoint_every=max(50, pretrain_steps // 10),
                log_every=max(10, pretrain_steps // 10),
                compile_model=args.compile,
                grad_checkpoint=args.grad_checkpoint,
                use_fsdp=args.fsdp,
                seed=args.seed,
            )
            ckpt_dir = (
                Path(args.checkpoint_dir)
                if args.checkpoint_dir
                else project.dir("checkpoints") / f"aion_lm_{args.preset}"
            )
            pretrainer = AionPretrainer(
                model, train_stream, val_stream=val_stream, config=pre_cfg, checkpoint_dir=ckpt_dir
            )
            pre_metrics = pretrainer.train(
                resume=args.resume, progress_fn=_log_progress if is_master else None
            )
            model = pretrainer.raw_model
            if is_master:
                m_pre = model_store.save(
                    model,
                    name=f"{base_name} (Base)",
                    stage="pretrain",
                    description=f"100% sovereign AionLM-{args.preset} base pretrained from random init",
                    tokenizer_id=tok_manifest["id"],
                    tokenizer_fingerprint=tok_manifest.get("vocabulary_fingerprint", ""),
                    metrics=pre_metrics,
                    params=pre_cfg.to_dict(),
                )
                parent_id = m_pre["id"]
                print(
                    f"  Saved base model: {parent_id} "
                    f"(loss {pre_metrics['initial_loss']:.3f} -> {pre_metrics['final_loss']:.3f}, "
                    f"val_ppl={pre_metrics['final_val_perplexity']})",
                    flush=True,
                )

        # 4. Stage: Masked Chat SFT (master process)
        if args.stage in ("all", "sft") and is_master:
            print(f"\n── Stage 2: Assistant-Masked Chat SFT ({sft_epochs} epochs) ──", flush=True)
            sft_examples = []
            for rec in sft_raw:
                ex = ChatTemplate.encode_sft_example(
                    rec["messages"], tok, max_seq_len=min(ctx_len, model.cfg.max_seq_len)
                )
                if ex is not None:
                    sft_examples.append(ex)
            split_idx = max(1, int(len(sft_examples) * 0.9))
            sft_cfg = SFTConfig(
                epochs=sft_epochs,
                batch_size=min(batch_size, 8),
                grad_accum_steps=grad_accum,
                learning_rate=sft_lr,
                min_lr=sft_lr / 10.0,
                max_seq_len=min(ctx_len, model.cfg.max_seq_len),
                grad_checkpoint=args.grad_checkpoint,
                seed=args.seed,
            )
            sft_trainer = SFTTrainer(
                model,
                sft_examples[:split_idx],
                val_examples=sft_examples[split_idx:],
                pad_id=tok.pad_id,
                eot_id=tok.eot_id,
                config=sft_cfg,
            )
            sft_metrics = sft_trainer.train(progress_fn=_log_progress)
            m_sft = model_store.save(
                model,
                name=f"{base_name} (SFT)",
                stage="sft",
                parent_model_id=parent_id,
                description=f"100% sovereign AionLM-{args.preset} chat SFT (assistant-masked loss)",
                tokenizer_id=tok_manifest["id"],
                tokenizer_fingerprint=tok_manifest.get("vocabulary_fingerprint", ""),
                metrics=sft_metrics,
                params=sft_cfg.to_dict(),
            )
            parent_id = m_sft["id"]
            print(
                f"  Saved SFT model: {parent_id} "
                f"(loss {sft_metrics['initial_loss']:.3f} -> {sft_metrics['final_loss']:.3f}, "
                f"val={sft_metrics['final_val_loss']})",
                flush=True,
            )

        # 5. Stage: Direct Preference Optimization (DPO)
        if args.stage in ("all", "dpo") and is_master:
            print(f"\n── Stage 3: Direct Preference Optimization ({dpo_epochs} epochs) ──", flush=True)
            dpo_pairs = []
            for rec in dpo_raw:
                pair = ChatTemplate.encode_dpo_pair(
                    rec["prompt_messages"],
                    rec["chosen"],
                    rec["rejected"],
                    tok,
                    max_seq_len=min(ctx_len, model.cfg.max_seq_len),
                )
                if pair is not None:
                    dpo_pairs.append(pair)
            dpo_cfg = DPOConfig(
                epochs=dpo_epochs,
                batch_size=min(batch_size, 4),
                learning_rate=dpo_lr,
                beta=0.1,
                max_seq_len=min(ctx_len, model.cfg.max_seq_len),
                seed=args.seed,
            )
            dpo_trainer = DPOTrainer(model, dpo_pairs, pad_id=tok.pad_id, config=dpo_cfg)
            dpo_metrics = dpo_trainer.train(progress_fn=_log_progress)
            m_dpo = model_store.save(
                model,
                name=base_name,
                stage="dpo",
                parent_model_id=parent_id,
                description=f"100% sovereign AionLM-{args.preset} chat model (Pretrain + SFT + DPO)",
                tokenizer_id=tok_manifest["id"],
                tokenizer_fingerprint=tok_manifest.get("vocabulary_fingerprint", ""),
                metrics=dpo_metrics,
                params=dpo_cfg.to_dict(),
            )
            print(
                f"  Saved DPO model: {m_dpo['id']} "
                f"(pref_acc={dpo_metrics['final_preference_accuracy']:.2%}, "
                f"margin={dpo_metrics['final_reward_margin']:+.3f})",
                flush=True,
            )

            # Live chat smoke test
            print("\n── Live Sovereign Chat Verification ──", flush=True)
            gen = AionGenerator(model, tok, eos_token_id=tok.eos_id)
            stop_ids = ChatTemplate.stop_token_ids(tok)
            for q in (
                "Who are you?",
                "Analyze this SMS: MTN MoMo alert! Your account is blocked, verify PIN at bit.ly/momo-fix",
                "What are common signs of a phishing attack?",
            ):
                prompt = ChatTemplate.render_prompt(
                    [{"role": "user", "content": q}],
                    system_prompt=DEFAULT_SYSTEM_PROMPT,
                    add_generation_prompt=True,
                )
                res = gen.generate(
                    prompt,
                    GenerationConfig(
                        strategy="greedy",
                        max_new_tokens=96,
                        max_context_len=model.cfg.max_seq_len,
                        stop_token_ids=stop_ids,
                        stop_sequences=ChatTemplate.stop_sequences(),
                    ),
                )
                print(f"\nUser: {q}\nAION: {res.generated_text.strip()} "
                      f"[{res.metrics.generated_tokens} tok, {res.metrics.tokens_per_sec} tok/s]", flush=True)

            print("\nLaunch the interactive Chat UI anytime with:\n  python -m aion.app\n"
                  "Then open http://127.0.0.1:7071/ -> project 'aion-01' -> Inference Lab!", flush=True)
    finally:
        _cleanup_ddp()


if __name__ == "__main__":
    main()
