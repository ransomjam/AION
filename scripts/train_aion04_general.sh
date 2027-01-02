#!/usr/bin/env bash
# train_aion04_general.sh — Continual General-Knowledge Pretraining + Track 1 SFT/DPO
# on top of your existing 113.3M sovereign checkpoint (AION-0.3-155M / v2).
#
# Designed to finish safely inside ONE unattended Kaggle GPU T4 x2 background run
# ("Save Version -> Save & Run All", ~7.5-9.5 hours, 12h limit):
#   1. Auto-discovers your unpacked/attached 113.3M bundle (.tar.gz or Kaggle dataset dir)
#   2. Tokenizes 900M FRESH, shuffled general-knowledge tokens from 4 bilingual sources:
#        - HuggingFaceFW/fineweb-edu (sample-10BT)
#        - HuggingFaceTB/smollm-corpus (cosmopedia-v2 textbooks)
#        - wikimedia/wikipedia (20231101.en — shuffled A-Z)
#        - wikimedia/wikipedia (20231101.fr — French encyclopedia A-Z)
#   3. Continually pretrains the 113.3M weights (5,500 steps on 2x T4 = ~721M fresh tokens,
#      lr=2.5e-4 -> 2.5e-5, fp16 + activation checkpointing)
#   4. Runs Paraphrase + Sovereign RAG + Self-Awareness + General Chat SFT (3 epochs)
#      and RPO-DPO (1 epoch) so AION gains broad EN/FR world knowledge WITHOUT losing
#      any Project AION, MoMo, Cybersecurity, or self-awareness mastery
#   5. Runs the 14-prompt Investor + General-Knowledge Benchmark & packs a verified bundle
#
# Usage (Kaggle background "Save & Run All" with GPU T4 x2 + Internet ON):
#   bash scripts/train_aion04_general.sh auto /kaggle/working/aion-04-general-bundle.tar.gz
set -euo pipefail

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONUNBUFFERED=1

IN_BUNDLE="${1:-auto}"
OUT_BUNDLE="${2:-/kaggle/working/aion-04-general-bundle.tar.gz}"
PROJECT="${AION_PROJECT:-aion-01}"
SHARDS_DIR="${AION_SHARDS_DIR:-/kaggle/temp/aion04_general_shards}"
CKPT_DIR="${AION_CKPT_DIR:-/kaggle/temp/aion04_ckpt}"
MAX_TOKENS="${AION_MAX_TOKENS:-900000000}"
SHUFFLE_SEED="${AION_SHUFFLE_SEED:-2027}"
PRETRAIN_LR="${AION_PRETRAIN_LR:-2.5e-4}"

mkdir -p "$SHARDS_DIR" "$CKPT_DIR" "$(dirname "$OUT_BUNDLE")"
NGPUS=$(nvidia-smi --list-gpus 2>/dev/null | wc -l || echo 0)
echo "=== AION-0.4-155M-General Continual Pretraining Pipeline | GPUs=$NGPUS ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
[ "$NGPUS" -ge 1 ] || { echo "ERROR: No GPU detected. Enable GPU T4 x2 in Kaggle Session options."; exit 1; }

# Auto-discover input bundle (.tar.gz or Kaggle auto-extracted dataset directory)
if [ -z "$IN_BUNDLE" ] || [ "$IN_BUNDLE" = "auto" ]; then
  IN_BUNDLE=$(find /kaggle/input /kaggle/working /content -maxdepth 4 \( -name "aion-155m-v2-bundle.tar.gz" -o -name "aion-155m-bundle.tar.gz" \) 2>/dev/null | head -n 1 || true)
  if [ -z "$IN_BUNDLE" ]; then
    MF=$(find /kaggle/input /kaggle/working /content -maxdepth 5 -name "bundle_manifest.json" 2>/dev/null | head -n 1 || true)
    if [ -n "$MF" ]; then
      IN_BUNDLE=$(dirname "$MF")
    fi
  fi
fi

if [ -z "$IN_BUNDLE" ] || [ ! -e "$IN_BUNDLE" ]; then
  echo "ERROR: Could not find aion-155m-bundle or aion-155m-v2-bundle under /kaggle/input, /kaggle/working, or /content."
  ls -la /kaggle/input 2>/dev/null || true
  exit 1
fi

if [ -f "$IN_BUNDLE" ]; then
  gzip -t "$IN_BUNDLE" && echo "Verified input archive: $IN_BUNDLE"
else
  echo "Detected auto-extracted bundle directory: $IN_BUNDLE"
fi

pip install -q --upgrade datasets

echo "── [1/6] Restoring existing 113.3M sovereign checkpoint ──"
python scripts/transfer_aion_lm.py unpack "$IN_BUNDLE" --project "$PROJECT"
PARENT_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print(AionModelStore(p.dir('models')).list()[0]['id'])")
TOK_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print(AionModelStore(p.dir('models')).open_manifest('$PARENT_ID')['tokenizer_id'])")
VOCAB=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print(AionModelStore(p.dir('models')).open_manifest('$PARENT_ID')['config']['vocab_size'])")
CTX=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print(AionModelStore(p.dir('models')).open_manifest('$PARENT_ID')['config']['max_seq_len'])")
echo "Continuing from parent=$PARENT_ID | tokenizer=$TOK_ID | vocab=$VOCAB | ctx=$CTX"

echo "── [2/6] Building Track 1 Bilingual Paraphrase + Sovereign RAG + General Chat Corpus ──"
python scripts/build_chat_corpus.py \
  --project "$PROJECT" \
  --cyber-count 1500 \
  --dpo-cyber-count 300 \
  --rag-count 1800 \
  --paraphrase-reps 16 \
  --include-open-chat \
  --open-sft-count 15000 \
  --open-dpo-count 2500

echo "── [3/6] Streaming & tokenizing ${MAX_TOKENS} fresh general-knowledge tokens (FineWeb-Edu + Cosmopedia v2 + EN/FR Wikipedia) ──"
if [ -z "$(ls -A "$SHARDS_DIR"/*.bin 2>/dev/null || true)" ]; then
  python scripts/prepare_shards.py \
    --project "$PROJECT" \
    --tokenizer-id "$TOK_ID" \
    --out-dir "$SHARDS_DIR" \
    --hf-mix \
      HuggingFaceFW/fineweb-edu:sample-10BT \
      HuggingFaceTB/smollm-corpus:cosmopedia-v2 \
      wikimedia/wikipedia:20231101.en \
      wikimedia/wikipedia:20231101.fr \
    --hf-shuffle-seed "$SHUFFLE_SEED" \
    --max-tokens "$MAX_TOKENS" \
    --tokens-per-shard 50000000 \
    --dtype uint16
fi

# Tune step budget to finish comfortably under Kaggle's 12h ceiling
if [ "$NGPUS" -gt 1 ]; then
  STEPS="${AION_PRETRAIN_STEPS:-5500}"
  echo "── [4/6] Continual Pretraining on ${NGPUS}x GPU (${STEPS} steps = ~$((STEPS * 131072 / 1000000))M fresh tokens, lr=${PRETRAIN_LR}) ──"
  torchrun --nproc_per_node="$NGPUS" scripts/train_aion_chat.py \
    --project "$PROJECT" --preset small --name "AION-0.4-155M-General" --stage pretrain \
    --from-model "$PARENT_ID" --vocab-size "$VOCAB" --context-length "$CTX" \
    --batch-size 4 --grad-accum 16 --pretrain-steps "$STEPS" --lr "$PRETRAIN_LR" \
    --shards-dir "$SHARDS_DIR" --checkpoint-dir "$CKPT_DIR" \
    --grad-checkpoint --skip-build-corpus --resume --seed "$SHUFFLE_SEED"
else
  STEPS="${AION_PRETRAIN_STEPS:-2800}"
  echo "── [4/6] Continual Pretraining on 1x GPU (${STEPS} steps = ~$((STEPS * 131072 / 1000000))M fresh tokens, lr=${PRETRAIN_LR}) ──"
  python scripts/train_aion_chat.py \
    --project "$PROJECT" --preset small --name "AION-0.4-155M-General" --stage pretrain \
    --from-model "$PARENT_ID" --vocab-size "$VOCAB" --context-length "$CTX" \
    --batch-size 4 --grad-accum 32 --pretrain-steps "$STEPS" --lr "$PRETRAIN_LR" \
    --shards-dir "$SHARDS_DIR" --checkpoint-dir "$CKPT_DIR" \
    --grad-checkpoint --skip-build-corpus --resume --seed "$SHUFFLE_SEED"
fi

echo "── [5/6] Post-Training: Masked SFT (3 epochs) + RPO-DPO (1 epoch) ──"
BASE_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print([m for m in AionModelStore(p.dir('models')).list() if m.get('stage')=='pretrain'][0]['id'])")
python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset small --name "AION-0.4-155M-General" --stage sft \
  --from-model "$BASE_ID" --vocab-size "$VOCAB" --context-length "$CTX" \
  --batch-size 4 --grad-accum 4 --sft-epochs 3 --sft-lr 7e-5 \
  --grad-checkpoint --skip-build-corpus

SFT_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print([m for m in AionModelStore(p.dir('models')).list() if m.get('stage')=='sft'][0]['id'])")
python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset small --name "AION-0.4-155M-General" --stage dpo \
  --from-model "$SFT_ID" --vocab-size "$VOCAB" --context-length "$CTX" \
  --batch-size 2 --dpo-epochs 1 --dpo-lr 6e-6 --skip-build-corpus

DPO_ID=$(python -c "import json; from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); store=AionModelStore(p.dir('models')); mid=[m for m in store.list() if m.get('stage')=='dpo'][0]['id']; mf=p.dir('models')/mid/'manifest.json'; d=json.loads(mf.read_text(encoding='utf-8')); d.setdefault('params', {})['rag_trained']=True; d['description']='100% sovereign AION-0.4-155M-General (Continual EN/FR General Knowledge + Sovereign RAG + Self-Awareness SFT/DPO)'; mf.write_text(json.dumps(d, indent=2), encoding='utf-8'); print(mid)")
echo "Tagged $DPO_ID with rag_trained=True"

echo "── [6/6] Running 14-Prompt Investor + General-Knowledge Benchmark & Packing Bundle ──"
python scripts/eval_aion_chat.py --project "$PROJECT" --model-id "$DPO_ID" --use-rag --max-new-tokens 128

python scripts/transfer_aion_lm.py pack --project "$PROJECT" --model-id "$DPO_ID" --out "$OUT_BUNDLE"
gzip -t "$OUT_BUNDLE"
echo "=== AION-0.4-155M-GENERAL COMPLETE -> $OUT_BUNDLE ==="
