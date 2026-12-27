#!/usr/bin/env bash
# polish_micro_sft.sh — 10-minute SFT + DPO upgrade on top of an existing AION bundle.
#
# Takes your already-pretrained aion-micro-bundle.tar.gz (e.g. on Google Drive),
# applies the <|eot|> stop-token packing fix + expanded EN/FR everyday greetings
# + 30k SmolTalk + 5k UltraFeedback DPO, and outputs aion-micro-v2-bundle.tar.gz.
#
# Usage on free Google Colab (T4 GPU):
#   %%bash
#   git clone -b aion-0.1-training https://github.com/ransomjam/AION.git /content/AION
#   cd /content/AION && bash scripts/polish_micro_sft.sh /content/drive/MyDrive/aion-micro-bundle.tar.gz /content/drive/MyDrive/aion-micro-v2-bundle.tar.gz
set -euo pipefail

IN_BUNDLE="${1:?Usage: bash scripts/polish_micro_sft.sh <input_bundle.tar.gz> [output_bundle.tar.gz]}"
OUT_BUNDLE="${2:-aion-micro-v2-bundle.tar.gz}"
PROJECT="${AION_PROJECT:-aion-01}"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
pip install -q --upgrade datasets

echo "── [1/4] Unpacking existing sovereign model bundle ──"
python scripts/transfer_aion_lm.py unpack "$IN_BUNDLE" --project "$PROJECT"
PARENT_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print(AionModelStore(p.dir('models')).list()[0]['id'])")
VOCAB=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print(AionModelStore(p.dir('models')).open_manifest('$PARENT_ID')['config']['vocab_size'])")
CTX=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print(AionModelStore(p.dir('models')).open_manifest('$PARENT_ID')['config']['max_seq_len'])")
echo "Polishing parent=$PARENT_ID (vocab=$VOCAB, ctx=$CTX)"

echo "── [2/4] Building expanded EN/FR + SmolTalk + UltraFeedback chat corpus ──"
python scripts/build_chat_corpus.py \
  --project "$PROJECT" \
  --cyber-count 1200 \
  --dpo-cyber-count 240 \
  --include-open-chat \
  --open-sft-count 30000 \
  --open-dpo-count 5000

echo "── [3/4] Running fixed-<|eot|> Packed SFT (2 epochs) + RPO-DPO (1 epoch) ──"
python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset micro --name "AION-Micro-v2" --stage sft \
  --from-model "$PARENT_ID" --vocab-size "$VOCAB" --context-length "$CTX" \
  --batch-size 8 --sft-epochs 2 --sft-lr 1.5e-4 --skip-build-corpus

SFT_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print([m for m in AionModelStore(p.dir('models')).list() if m.get('stage')=='sft'][0]['id'])")
python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset micro --name "AION-Micro-v2" --stage dpo \
  --from-model "$SFT_ID" --vocab-size "$VOCAB" --context-length "$CTX" \
  --batch-size 4 --dpo-epochs 1 --dpo-lr 1.2e-5 --skip-build-corpus

echo "── [4/4] Packing SHA-256 verified bundle -> $OUT_BUNDLE ──"
python scripts/transfer_aion_lm.py pack --project "$PROJECT" --latest --out "$OUT_BUNDLE"
echo "=== POLISH COMPLETE: $OUT_BUNDLE ==="
