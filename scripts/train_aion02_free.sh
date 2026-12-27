#!/usr/bin/env bash
# train_aion02_free.sh — Next-gen 48M-param sovereign AION-0.2-Free (100% Free GPU).
#
# Major leap over AION-Micro (14M / 512 ctx / 4k vocab / 150M tokens):
#   - 48M parameters (d_model=512, 12 layers, 8 heads, 4 kv_heads, d_ff=1408)
#   - 1,024-token multi-turn context window (2x longer!)
#   - 8,192-vocab sovereign chat BPE tokenizer (better compression & fluency)
#   - Interleaved FineWeb-Edu + Cosmopedia v2 synthetic textbooks (~700M tokens)
#   - Fixed-<|eot|> Packed SFT (40k SmolTalk + EN/FR + AION-Cyber) + RPO-DPO (6k pairs)
#   - Fits inside ONE free Kaggle GPU T4 x2 (12h) commit, or resumable Colab runs!
set -euo pipefail

# Prevent NCCL PCIe P2P deadlocks on virtualized Kaggle T4 x2 and stream logs live
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONUNBUFFERED=1

PROJECT="${AION_PROJECT:-aion-01}"
OUT_BUNDLE="${AION_OUT_BUNDLE:-/kaggle/working/aion-02-medium-bundle.tar.gz}"
SHARDS_DIR="${AION_SHARDS_DIR:-/kaggle/temp/aion02_shards}"
VOCAB="${AION_VOCAB:-8192}"
CTX="${AION_CTX:-1024}"
MAX_TOKENS="${AION_MAX_TOKENS:-700000000}"
PRETRAIN_STEPS="${AION_PRETRAIN_STEPS:-9000}"
OPEN_SFT="${AION_OPEN_SFT:-40000}"
OPEN_DPO="${AION_OPEN_DPO:-6000}"

mkdir -p "$SHARDS_DIR" "$(dirname "$OUT_BUNDLE")"

NGPUS=$(nvidia-smi --list-gpus 2>/dev/null | wc -l || echo 0)
echo "=== AION-0.2-Free Sovereign Pipeline (48M | ctx=$CTX | vocab=$VOCAB | GPUs=$NGPUS) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
if [ "$NGPUS" -lt 1 ]; then
  echo "ERROR: No GPU detected."
  exit 1
fi

pip install -q --upgrade datasets

echo "── [1/5] Building 40k SmolTalk + 6k UltraFeedback + EN/FR AION chat datasets ──"
python scripts/build_chat_corpus.py \
  --project "$PROJECT" \
  --cyber-count 1800 \
  --dpo-cyber-count 360 \
  --include-open-chat \
  --open-sft-count "$OPEN_SFT" \
  --open-dpo-count "$OPEN_DPO"

echo "── [2/5] Training 8,192-vocab sovereign chat BPE tokenizer ──"
python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset medium --stage tokenizer \
  --vocab-size "$VOCAB" --skip-build-corpus

echo "── [3/5] Streaming $MAX_TOKENS tokens (FineWeb-Edu + Cosmopedia v2 textbooks) ──"
if [ -z "$(ls -A "$SHARDS_DIR"/*.bin 2>/dev/null || true)" ]; then
  python scripts/prepare_shards.py \
    --project "$PROJECT" \
    --out-dir "$SHARDS_DIR" \
    --hf-mix HuggingFaceFW/fineweb-edu:sample-10BT HuggingFaceTB/smollm-corpus:cosmopedia-v2 \
    --max-tokens "$MAX_TOKENS" \
    --tokens-per-shard 50000000 \
    --dtype uint16
fi

echo "── [4/5] Sovereign Pretraining AION-0.2-Medium ($PRETRAIN_STEPS steps, fp16, $NGPUS GPU(s)) ──"
if [ "$NGPUS" -gt 1 ]; then
  torchrun --nproc_per_node="$NGPUS" scripts/train_aion_chat.py \
    --project "$PROJECT" --preset medium --name "AION-0.2-Medium" --stage pretrain \
    --vocab-size "$VOCAB" --context-length "$CTX" \
    --batch-size 8 --grad-accum 4 --pretrain-steps "$PRETRAIN_STEPS" \
    --shards-dir "$SHARDS_DIR" --skip-build-corpus --resume
else
  python scripts/train_aion_chat.py \
    --project "$PROJECT" --preset medium --name "AION-0.2-Medium" --stage pretrain \
    --vocab-size "$VOCAB" --context-length "$CTX" \
    --batch-size 8 --grad-accum 8 --pretrain-steps "$PRETRAIN_STEPS" \
    --shards-dir "$SHARDS_DIR" --skip-build-corpus --resume
fi

BASE_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print([m for m in AionModelStore(p.dir('models')).list() if m.get('stage')=='pretrain'][0]['id'])")
echo "Base model: $BASE_ID"

echo "── [5/5] Fixed-<|eot|> Packed SFT + RPO-DPO + Bundle Export ──"
python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset medium --name "AION-0.2-Medium" --stage sft \
  --from-model "$BASE_ID" --vocab-size "$VOCAB" --context-length "$CTX" \
  --batch-size 4 --grad-accum 2 --sft-epochs 2 --skip-build-corpus

SFT_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print([m for m in AionModelStore(p.dir('models')).list() if m.get('stage')=='sft'][0]['id'])")
python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset medium --name "AION-0.2-Medium" --stage dpo \
  --from-model "$SFT_ID" --vocab-size "$VOCAB" --context-length "$CTX" \
  --batch-size 2 --dpo-epochs 1 --skip-build-corpus

python scripts/transfer_aion_lm.py pack --project "$PROJECT" --latest --out "$OUT_BUNDLE"
echo "=== AION-0.2-Medium COMPLETE -> $OUT_BUNDLE ==="
