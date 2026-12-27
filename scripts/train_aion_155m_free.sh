#!/usr/bin/env bash
# train_aion_155m_free.sh — Multi-session resumable 155M (AION-0.3) trainer for free GPUs.
#
# Uses activation checkpointing (--grad-checkpoint) + fp16 Tensor Cores + external
# checkpoint directory (--checkpoint-dir) so you can chain multiple free Kaggle
# GPU T4 x2 (12h) or Google Colab + Drive sessions with --resume until 155M
# completes 2B-3B tokens at $0!
#
# Example (Colab with Drive checkpoint persistence):
#   AION_CKPT_DIR=/content/drive/MyDrive/aion_155m_ckpt \
#   AION_OUT_BUNDLE=/content/aion-155m-bundle.tar.gz \
#   bash scripts/train_aion_155m_free.sh
set -euo pipefail

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONUNBUFFERED=1

PROJECT="${AION_PROJECT:-aion-01}"
CKPT_DIR="${AION_CKPT_DIR:-/kaggle/working/aion_155m_ckpt}"
SHARDS_DIR="${AION_SHARDS_DIR:-/kaggle/temp/aion155m_shards}"
OUT_BUNDLE="${AION_OUT_BUNDLE:-/kaggle/working/aion-155m-bundle.tar.gz}"
VOCAB="${AION_VOCAB:-16384}"
CTX="${AION_CTX:-1024}"
MAX_TOKENS="${AION_MAX_TOKENS:-1500000000}"
TOTAL_STEPS="${AION_PRETRAIN_STEPS:-18000}"

mkdir -p "$CKPT_DIR" "$SHARDS_DIR" "$(dirname "$OUT_BUNDLE")"
NGPUS=$(nvidia-smi --list-gpus 2>/dev/null | wc -l || echo 0)
echo "=== AION-0.3 Resumable 155M Free Pipeline | GPUs=$NGPUS | ckpt=$CKPT_DIR ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
[ "$NGPUS" -ge 1 ] || { echo "ERROR: No GPU detected."; exit 1; }

pip install -q --upgrade datasets

if [ ! -f "workspace/projects/$PROJECT/exports/aion_sft.jsonl" ]; then
  python scripts/build_chat_corpus.py \
    --project "$PROJECT" --cyber-count 2500 --dpo-cyber-count 500 \
    --include-open-chat --open-sft-count 50000 --open-dpo-count 8000
fi

python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset small --stage tokenizer \
  --vocab-size "$VOCAB" --skip-build-corpus

if [ -z "$(ls -A "$SHARDS_DIR"/*.bin 2>/dev/null || true)" ]; then
  python scripts/prepare_shards.py \
    --project "$PROJECT" --out-dir "$SHARDS_DIR" \
    --hf-mix HuggingFaceFW/fineweb-edu:sample-10BT HuggingFaceTB/smollm-corpus:cosmopedia-v2 \
    --max-tokens "$MAX_TOKENS" --tokens-per-shard 50000000 --dtype uint16
fi

if [ "$NGPUS" -gt 1 ]; then
  torchrun --nproc_per_node="$NGPUS" scripts/train_aion_chat.py \
    --project "$PROJECT" --preset small --name "AION-0.3-155M" --stage pretrain \
    --vocab-size "$VOCAB" --context-length "$CTX" \
    --batch-size 4 --grad-accum 16 --pretrain-steps "$TOTAL_STEPS" \
    --shards-dir "$SHARDS_DIR" --checkpoint-dir "$CKPT_DIR" \
    --grad-checkpoint --skip-build-corpus --resume
else
  python scripts/train_aion_chat.py \
    --project "$PROJECT" --preset small --name "AION-0.3-155M" --stage pretrain \
    --vocab-size "$VOCAB" --context-length "$CTX" \
    --batch-size 4 --grad-accum 32 --pretrain-steps "$TOTAL_STEPS" \
    --shards-dir "$SHARDS_DIR" --checkpoint-dir "$CKPT_DIR" \
    --grad-checkpoint --skip-build-corpus --resume
fi

BASE_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print([m for m in AionModelStore(p.dir('models')).list() if m.get('stage')=='pretrain'][0]['id'])")
python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset small --name "AION-0.3-155M" --stage sft \
  --from-model "$BASE_ID" --vocab-size "$VOCAB" --context-length "$CTX" \
  --batch-size 4 --grad-accum 4 --sft-epochs 2 --grad-checkpoint --skip-build-corpus

SFT_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print([m for m in AionModelStore(p.dir('models')).list() if m.get('stage')=='sft'][0]['id'])")
python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset small --name "AION-0.3-155M" --stage dpo \
  --from-model "$SFT_ID" --vocab-size "$VOCAB" --context-length "$CTX" \
  --batch-size 2 --dpo-epochs 1 --skip-build-corpus

python scripts/transfer_aion_lm.py pack --project "$PROJECT" --latest --out "$OUT_BUNDLE"
echo "=== AION-0.3-155M COMPLETE -> $OUT_BUNDLE ==="
