#!/usr/bin/env bash
# polish_155m_self_awareness.sh — Fast ~12-minute SFT + RPO-DPO polish on top of
# aion-155m-bundle.tar.gz to bake native weight-level self-awareness, bilingual
# conversational follow-ups, and anti-hallucination DPO directly into the 113.3M weights.
#
# Usage on free Colab (T4) or Kaggle (T4 x2):
#   bash scripts/polish_155m_self_awareness.sh /path/to/aion-155m-bundle.tar.gz /path/to/aion-155m-v2-bundle.tar.gz
set -euo pipefail

IN_BUNDLE="${1:?Usage: bash scripts/polish_155m_self_awareness.sh <input_bundle.tar.gz> [output_bundle.tar.gz]}"
OUT_BUNDLE="${2:-aion-155m-v2-bundle.tar.gz}"
PROJECT="${AION_PROJECT:-aion-01}"

export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
pip install -q --upgrade datasets

echo "── [1/4] Unpacking existing 113.3M sovereign bundle ──"
python scripts/transfer_aion_lm.py unpack "$IN_BUNDLE" --project "$PROJECT"
PARENT_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print(AionModelStore(p.dir('models')).list()[0]['id'])")
VOCAB=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print(AionModelStore(p.dir('models')).open_manifest('$PARENT_ID')['config']['vocab_size'])")
CTX=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print(AionModelStore(p.dir('models')).open_manifest('$PARENT_ID')['config']['max_seq_len'])")
echo "Polishing parent=$PARENT_ID (vocab=$VOCAB, ctx=$CTX)"

echo "── [2/4] Building self-awareness + bilingual EN/FR + SmolTalk/UltraFeedback corpus ──"
python scripts/build_chat_corpus.py \
  --project "$PROJECT" \
  --cyber-count 1500 \
  --dpo-cyber-count 300 \
  --include-open-chat \
  --open-sft-count 18000 \
  --open-dpo-count 3000

echo "── [3/4] Running Self-Awareness SFT (2 epochs) + RPO-DPO (1 epoch) ──"
python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset small --name "AION-0.3-155M-v2" --stage sft \
  --from-model "$PARENT_ID" --vocab-size "$VOCAB" --context-length "$CTX" \
  --batch-size 4 --sft-epochs 2 --sft-lr 8e-5 --skip-build-corpus

SFT_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print([m for m in AionModelStore(p.dir('models')).list() if m.get('stage')=='sft'][0]['id'])")
python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset small --name "AION-0.3-155M-v2" --stage dpo \
  --from-model "$SFT_ID" --vocab-size "$VOCAB" --context-length "$CTX" \
  --batch-size 2 --dpo-epochs 1 --dpo-lr 8e-6 --skip-build-corpus

echo "── [4/4] Packing SHA-256 verified bundle -> $OUT_BUNDLE ──"
python scripts/transfer_aion_lm.py pack --project "$PROJECT" --latest --out "$OUT_BUNDLE"
gzip -t "$OUT_BUNDLE"
echo "=== SELF-AWARENESS POLISH COMPLETE: $OUT_BUNDLE ==="
