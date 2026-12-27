#!/usr/bin/env bash
# kaggle_train_aion.sh — 100% Free Kaggle GPU (T4 x2 or P100) sovereign training pipeline.
#
# Tuned specifically for Kaggle's free tier:
# - Uses native fp16 Tensor Cores + GradScaler on T4 GPUs (never slow emulated bf16)
# - Uses BOTH free T4 GPUs in parallel via torchrun DDP when 2 GPUs are detected
# - Stores large pretraining shards in /kaggle/tmp so /kaggle/working stays clean
# - Fits comfortably inside a single 12-hour "Save & Run All" unattended commit
# - Outputs SHA-256 verified bundle directly to /kaggle/working/aion-micro-bundle.tar.gz
#
# Usage inside a Kaggle Notebook cell (Accelerator: GPU T4 x2, Internet: ON):
#   %%bash
#   git clone -b aion-0.1-training https://github.com/ransomjam/AION.git /kaggle/working/AION
#   cd /kaggle/working/AION && bash scripts/kaggle_train_aion.sh
set -euo pipefail

# Prevent NCCL PCIe P2P deadlocks on virtualized Kaggle T4 x2 and stream logs live
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONUNBUFFERED=1

PROJECT="${AION_PROJECT:-aion-01}"
OUT_BUNDLE="${AION_OUT_BUNDLE:-/kaggle/working/aion-micro-bundle.tar.gz}"
SHARDS_DIR="${AION_SHARDS_DIR:-/kaggle/tmp/aion_shards}"
VOCAB="${AION_VOCAB:-4096}"
CTX="${AION_CTX:-512}"
MAX_TOKENS="${AION_MAX_TOKENS:-300000000}"
PRETRAIN_STEPS="${AION_PRETRAIN_STEPS:-6000}"
OPEN_SFT="${AION_OPEN_SFT:-25000}"
OPEN_DPO="${AION_OPEN_DPO:-4000}"

mkdir -p "$SHARDS_DIR" "$(dirname "$OUT_BUNDLE")"

NGPUS=$(nvidia-smi --list-gpus 2>/dev/null | wc -l || echo 0)
echo "=== AION Free Kaggle Sovereign Pipeline ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "Detected GPUs: $NGPUS | vocab=$VOCAB | ctx=$CTX | pretrain_steps=$PRETRAIN_STEPS"
if [ "$NGPUS" -lt 1 ]; then
  echo "ERROR: No GPU detected. Enable Accelerator -> GPU T4 x2 in Kaggle Notebook Options."
  exit 1
fi

pip install -q --upgrade datasets

echo ""
echo "── [1/5] Building blended open-chat + AION SFT & DPO datasets ──"
python scripts/build_chat_corpus.py \
  --project "$PROJECT" \
  --cyber-count 1200 \
  --dpo-cyber-count 240 \
  --include-open-chat \
  --open-sft-count "$OPEN_SFT" \
  --open-dpo-count "$OPEN_DPO"

echo ""
echo "── [2/5] Training sovereign chat BPE tokenizer (vocab=$VOCAB) ──"
python scripts/train_aion_chat.py \
  --project "$PROJECT" \
  --preset micro \
  --stage tokenizer \
  --vocab-size "$VOCAB" \
  --skip-build-corpus

echo ""
echo "── [3/5] Streaming $MAX_TOKENS tokens of FineWeb-Edu into binary shards ──"
if [ -z "$(ls -A "$SHARDS_DIR"/*.bin 2>/dev/null || true)" ]; then
  python scripts/prepare_shards.py \
    --project "$PROJECT" \
    --out-dir "$SHARDS_DIR" \
    --hf-dataset HuggingFaceFW/fineweb-edu \
    --hf-config sample-10BT \
    --max-tokens "$MAX_TOKENS" \
    --tokens-per-shard 50000000 \
    --dtype uint16
fi

echo ""
echo "── [4/5] Sovereign Pretraining ($PRETRAIN_STEPS steps, fp16 Tensor Cores, $NGPUS GPU(s)) ──"
if [ "$NGPUS" -gt 1 ]; then
  torchrun --nproc_per_node="$NGPUS" scripts/train_aion_chat.py \
    --project "$PROJECT" --preset micro --stage pretrain \
    --vocab-size "$VOCAB" --context-length "$CTX" \
    --batch-size 16 --grad-accum 2 --pretrain-steps "$PRETRAIN_STEPS" \
    --shards-dir "$SHARDS_DIR" --skip-build-corpus --resume
else
  python scripts/train_aion_chat.py \
    --project "$PROJECT" --preset micro --stage pretrain \
    --vocab-size "$VOCAB" --context-length "$CTX" \
    --batch-size 16 --grad-accum 4 --pretrain-steps "$PRETRAIN_STEPS" \
    --shards-dir "$SHARDS_DIR" --skip-build-corpus --resume
fi

BASE_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print([m for m in AionModelStore(p.dir('models')).list() if m.get('stage')=='pretrain'][0]['id'])")
echo "Base model: $BASE_ID"

echo ""
echo "── [5/5] Packed Masked Chat SFT + RPO-Anchored DPO + Bundle Export ──"
python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset micro --stage sft --from-model "$BASE_ID" \
  --vocab-size "$VOCAB" --context-length "$CTX" \
  --batch-size 8 --sft-epochs 2 --skip-build-corpus

SFT_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print([m for m in AionModelStore(p.dir('models')).list() if m.get('stage')=='sft'][0]['id'])")
echo "SFT model: $SFT_ID"

python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset micro --stage dpo --from-model "$SFT_ID" \
  --vocab-size "$VOCAB" --context-length "$CTX" \
  --batch-size 4 --dpo-epochs 1 --skip-build-corpus

python scripts/transfer_aion_lm.py pack \
  --project "$PROJECT" --latest --out "$OUT_BUNDLE"

echo ""
echo "=== DONE! Download $OUT_BUNDLE from Kaggle Output and run on your laptop: ==="
echo "  python scripts/transfer_aion_lm.py unpack aion-micro-bundle.tar.gz --project $PROJECT"
echo "  python -m aion.app"
