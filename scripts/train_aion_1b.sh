#!/usr/bin/env bash
# train_aion_1b.sh — Flagship 1.0B–1.2B Sovereign AION-1.0 Multi-GPU Launcher.
#
# Designed for grant compute (Google Cloud / AWS / Azure / NVIDIA Inception
# credits) or rented 4x/8x H100 / A100 nodes.
# Uses FSDP + Activation Checkpointing + bf16 FlashAttention + Fused AdamW.
#
# Usage (inside tmux on an 8x H100 or 4x A100 node):
#   bash scripts/train_aion_1b.sh
set -euo pipefail

export PYTHONUNBUFFERED=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

PROJECT="${AION_PROJECT:-aion-01}"
SHARDS_DIR="${AION_SHARDS_DIR:-/workspace/aion_1b_shards}"
CKPT_DIR="${AION_CKPT_DIR:-/workspace/aion_1b_ckpt}"
OUT_BUNDLE="${AION_OUT_BUNDLE:-/workspace/aion-1.0-1b-bundle.tar.gz}"
VOCAB="${AION_VOCAB:-32768}"
CTX="${AION_CTX:-4096}"
MAX_TOKENS="${AION_MAX_TOKENS:-25000000000}"   # 25B tokens (Chinchilla-optimal for 1.2B)
PRETRAIN_STEPS="${AION_PRETRAIN_STEPS:-50000}"

mkdir -p "$SHARDS_DIR" "$CKPT_DIR" "$(dirname "$OUT_BUNDLE")"
NGPUS=$(nvidia-smi --list-gpus 2>/dev/null | wc -l || echo 0)
echo "=== AION-1.0 Flagship (1.2B | ctx=$CTX | vocab=$VOCAB | GPUs=$NGPUS) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
[ "$NGPUS" -ge 1 ] || { echo "ERROR: No CUDA GPUs detected."; exit 1; }

pip install -q --upgrade numpy datasets

echo "── [1/5] Building 200k SmolTalk + 25k UltraFeedback + AION EN/FR chat datasets ──"
python scripts/build_chat_corpus.py \
  --project "$PROJECT" --cyber-count 6000 --dpo-cyber-count 1200 \
  --include-open-chat --open-sft-count 200000 --open-dpo-count 25000

echo "── [2/5] Training 32,768-vocab sovereign chat BPE tokenizer ──"
python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset flagship --stage tokenizer \
  --vocab-size "$VOCAB" --skip-build-corpus

echo "── [3/5] Streaming $MAX_TOKENS tokens (FineWeb-Edu + Cosmopedia v2) ──"
if [ -z "$(ls -A "$SHARDS_DIR"/*.bin 2>/dev/null || true)" ]; then
  python scripts/prepare_shards.py \
    --project "$PROJECT" --out-dir "$SHARDS_DIR" \
    --hf-mix HuggingFaceFW/fineweb-edu:sample-10BT HuggingFaceTB/smollm-corpus:cosmopedia-v2 \
    --max-tokens "$MAX_TOKENS" --tokens-per-shard 100000000 --dtype uint16
fi

echo "── [4/5] Sovereign 1.2B FSDP + bf16 Pretraining ($PRETRAIN_STEPS steps) ──"
if [ "$NGPUS" -gt 1 ]; then
  torchrun --nproc_per_node="$NGPUS" scripts/train_aion_chat.py \
    --project "$PROJECT" --preset flagship --name "AION-1.0-1B" --stage pretrain \
    --vocab-size "$VOCAB" --context-length "$CTX" \
    --batch-size 4 --grad-accum 16 --pretrain-steps "$PRETRAIN_STEPS" \
    --shards-dir "$SHARDS_DIR" --checkpoint-dir "$CKPT_DIR" \
    --grad-checkpoint --fsdp --skip-build-corpus --resume
else
  python scripts/train_aion_chat.py \
    --project "$PROJECT" --preset flagship --name "AION-1.0-1B" --stage pretrain \
    --vocab-size "$VOCAB" --context-length "$CTX" \
    --batch-size 2 --grad-accum 64 --pretrain-steps "$PRETRAIN_STEPS" \
    --shards-dir "$SHARDS_DIR" --checkpoint-dir "$CKPT_DIR" \
    --grad-checkpoint --skip-build-corpus --resume
fi

BASE_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print([m for m in AionModelStore(p.dir('models')).list() if m.get('stage')=='pretrain'][0]['id'])")
echo "Base 1B model: $BASE_ID"

echo "── [5/5] Fixed-<|eot|> Packed SFT + RPO-Anchored DPO + Bundle Export ──"
python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset flagship --name "AION-1.0-1B" --stage sft \
  --from-model "$BASE_ID" --vocab-size "$VOCAB" --context-length "$CTX" \
  --batch-size 4 --grad-accum 8 --sft-epochs 2 --grad-checkpoint --skip-build-corpus

SFT_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print([m for m in AionModelStore(p.dir('models')).list() if m.get('stage')=='sft'][0]['id'])")
python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset flagship --name "AION-1.0-1B" --stage dpo \
  --from-model "$SFT_ID" --vocab-size "$VOCAB" --context-length "$CTX" \
  --batch-size 2 --dpo-epochs 1 --skip-build-corpus

python scripts/transfer_aion_lm.py pack --project "$PROJECT" --latest --out "$OUT_BUNDLE"
echo "=== AION-1.0-1B COMPLETE -> $OUT_BUNDLE ==="
