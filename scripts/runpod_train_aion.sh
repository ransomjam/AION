#!/usr/bin/env bash
# runpod_train_aion.sh — One-command sovereign GPU training pipeline for AION.
#
# Usage (inside tmux on a RunPod / Lambda / Vast GPU machine):
#   bash scripts/runpod_train_aion.sh micro      # ~18M params, 300M tokens (~$2-$4 on 1x 4090)
#   bash scripts/runpod_train_aion.sh small      # ~155M params, 3B tokens (~$45-$90 on 1x H100 / 4x 4090)
#   bash scripts/runpod_train_aion.sh base       # ~500M params, 30B tokens (8x H100 DDP)
set -euo pipefail

PRESET="${1:-micro}"
PROJECT="${AION_PROJECT:-aion-01}"
SHARDS_DIR="${AION_SHARDS_DIR:-/workspace/aion_shards_${PRESET}}"
STATUS_FILE="workspace/ops_status.json"
mkdir -p workspace "$SHARDS_DIR"

NGPUS=$(nvidia-smi --list-gpus 2>/dev/null | wc -l || echo 0)
if [ "$NGPUS" -lt 1 ]; then
  echo "ERROR: No NVIDIA GPU detected. Run this script on a CUDA GPU pod."
  exit 1
fi

case "$PRESET" in
  micro)
    VOCAB=4096; CTX=1024; BATCH=32; ACCUM=2; STEPS=6000; MAX_TOK=350000000
    OPEN_SFT=30000; OPEN_DPO=5000; SFT_EP=2; DPO_EP=1
    ;;
  small)
    VOCAB=16384; CTX=2048; BATCH=16; ACCUM=8; STEPS=18000; MAX_TOK=3000000000
    OPEN_SFT=80000; OPEN_DPO=12000; SFT_EP=2; DPO_EP=1
    ;;
  base)
    VOCAB=32768; CTX=4096; BATCH=8; ACCUM=16; STEPS=50000; MAX_TOK=25000000000
    OPEN_SFT=150000; OPEN_DPO=20000; SFT_EP=2; DPO_EP=1
    ;;
  *)
    echo "Unknown preset: $PRESET (use micro | small | base)"
    exit 1
    ;;
esac

write_status() {
  python -c "import json, time; open('$STATUS_FILE','w').write(json.dumps({'preset':'$PRESET','phase':'$1','gpus':$NGPUS,'ts':time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, indent=2))"
}

echo "=== AION Sovereign GPU Pipeline | preset=$PRESET | GPUs=$NGPUS | vocab=$VOCAB | ctx=$CTX ==="
write_status "deps"
pip install -q --upgrade numpy datasets

write_status "chat_corpus"
python scripts/build_chat_corpus.py \
  --project "$PROJECT" \
  --cyber-count 1500 \
  --dpo-cyber-count 300 \
  --include-open-chat \
  --open-sft-count "$OPEN_SFT" \
  --open-dpo-count "$OPEN_DPO"

write_status "tokenizer"
python scripts/train_aion_chat.py \
  --project "$PROJECT" \
  --preset "$PRESET" \
  --stage tokenizer \
  --vocab-size "$VOCAB" \
  --skip-build-corpus

write_status "shards"
if [ -z "$(ls -A "$SHARDS_DIR"/*.bin 2>/dev/null || true)" ]; then
  python scripts/prepare_shards.py \
    --project "$PROJECT" \
    --out-dir "$SHARDS_DIR" \
    --hf-dataset HuggingFaceFW/fineweb-edu \
    --hf-config sample-10BT \
    --max-tokens "$MAX_TOK" \
    --tokens-per-shard 50000000 \
    --dtype uint16
fi

write_status "pretrain"
if [ "$NGPUS" -gt 1 ]; then
  torchrun --nproc_per_node="$NGPUS" scripts/train_aion_chat.py \
    --project "$PROJECT" --preset "$PRESET" --stage pretrain \
    --vocab-size "$VOCAB" --context-length "$CTX" \
    --batch-size "$BATCH" --grad-accum "$ACCUM" \
    --pretrain-steps "$STEPS" --shards-dir "$SHARDS_DIR" \
    --skip-build-corpus --compile --resume
else
  python scripts/train_aion_chat.py \
    --project "$PROJECT" --preset "$PRESET" --stage pretrain \
    --vocab-size "$VOCAB" --context-length "$CTX" \
    --batch-size "$BATCH" --grad-accum "$ACCUM" \
    --pretrain-steps "$STEPS" --shards-dir "$SHARDS_DIR" \
    --skip-build-corpus --compile --resume
fi

BASE_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); ms=[m for m in AionModelStore(p.dir('models')).list() if m.get('stage')=='pretrain']; print(ms[0]['id'])")
echo "Base model: $BASE_ID"

write_status "sft"
python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset "$PRESET" --stage sft \
  --from-model "$BASE_ID" --vocab-size "$VOCAB" --context-length "$CTX" \
  --batch-size 8 --sft-epochs "$SFT_EP" --skip-build-corpus

SFT_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); ms=[m for m in AionModelStore(p.dir('models')).list() if m.get('stage')=='sft']; print(ms[0]['id'])")
echo "SFT model: $SFT_ID"

write_status "dpo"
python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset "$PRESET" --stage dpo \
  --from-model "$SFT_ID" --vocab-size "$VOCAB" --context-length "$CTX" \
  --batch-size 4 --dpo-epochs "$DPO_EP" --skip-build-corpus

write_status "package"
BUNDLE="aion-${PRESET}-bundle.tar.gz"
python scripts/transfer_aion_lm.py pack --project "$PROJECT" --latest --out "$BUNDLE"

write_status "done"
echo "=== COMPLETE! Download $BUNDLE to your laptop and run: ==="
echo "  python scripts/transfer_aion_lm.py unpack $BUNDLE --project $PROJECT"
