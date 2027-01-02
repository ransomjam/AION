#!/usr/bin/env bash
# polish_155m_self_awareness.sh — Track 1 Polish (~20-25 min on free T4 GPU).
#
# Upgrades aion-155m-bundle.tar.gz -> AION-0.3-155M-v2 with:
#   1. ~3,100 diverse paraphrased EN/FR sovereign dialogues (Project AION,
#      capabilities, MTN MoMo / Orange Money, cybersecurity, AI/transformers,
#      conversational reactions, and honest out-of-scope abstention)
#   2. 1,600 Sovereign RAG-grounded SFT examples (80% reading + 20% negative abstention)
#   3. 1,500 balanced EN/FR cyber & scam threat-triage dialogues
#   4. 10,000 quality-filtered SmolTalk + 2,000 quality-filtered UltraFeedback pairs
#      (no third-party AI identity leaks, no creative-roleplay bloat)
#   5. Live 10-prompt Investor Readiness Benchmark before packing!
#
# Usage on free Colab (T4) or Kaggle (T4 / T4 x2):
#   bash scripts/polish_155m_self_awareness.sh /path/to/aion-155m-bundle.tar.gz /path/to/aion-155m-v2-bundle.tar.gz
set -euo pipefail

IN_BUNDLE="${1:-auto}"
OUT_BUNDLE="${2:-aion-155m-v2-bundle.tar.gz}"
PROJECT="${AION_PROJECT:-aion-01}"

export PYTHONUNBUFFERED=1
echo "=== AION-0.3-155M-v2 Track 1 Sovereign Polish ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# Auto-discover either a .tar.gz archive OR a Kaggle auto-extracted dataset directory
if [ -z "$IN_BUNDLE" ] || [ "$IN_BUNDLE" = "auto" ]; then
  IN_BUNDLE=$(find /kaggle/input /kaggle/working /content -maxdepth 4 -name "aion-155m-bundle.tar.gz" 2>/dev/null | head -n 1 || true)
  if [ -z "$IN_BUNDLE" ]; then
    MF=$(find /kaggle/input /kaggle/working /content -maxdepth 5 -name "bundle_manifest.json" 2>/dev/null | head -n 1 || true)
    if [ -n "$MF" ]; then
      IN_BUNDLE=$(dirname "$MF")
    fi
  fi
fi

if [ -z "$IN_BUNDLE" ] || [ ! -e "$IN_BUNDLE" ]; then
  echo "ERROR: Could not find aion-155m-bundle.tar.gz or an extracted bundle_manifest.json."
  echo "Searched /kaggle/input, /kaggle/working, /content."
  ls -la /kaggle/input 2>/dev/null || true
  exit 1
fi

if [ -f "$IN_BUNDLE" ]; then
  gzip -t "$IN_BUNDLE" && echo "Verified input archive: $IN_BUNDLE"
else
  echo "Detected auto-extracted bundle directory (Kaggle dataset): $IN_BUNDLE"
fi
pip install -q --upgrade datasets

echo "── [1/5] Unpacking existing 113.3M sovereign bundle ──"
python scripts/transfer_aion_lm.py unpack "$IN_BUNDLE" --project "$PROJECT"
PARENT_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print(AionModelStore(p.dir('models')).list()[0]['id'])")
VOCAB=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print(AionModelStore(p.dir('models')).open_manifest('$PARENT_ID')['config']['vocab_size'])")
CTX=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print(AionModelStore(p.dir('models')).open_manifest('$PARENT_ID')['config']['max_seq_len'])")
echo "Polishing parent=$PARENT_ID (vocab=$VOCAB, ctx=$CTX)"

echo "── [2/5] Building Track 1 Paraphrase + Sovereign RAG + Quality-Filtered Corpus ──"
python scripts/build_chat_corpus.py \
  --project "$PROJECT" \
  --cyber-count 1500 \
  --dpo-cyber-count 300 \
  --rag-count 1600 \
  --paraphrase-reps 14 \
  --include-open-chat \
  --open-sft-count 10000 \
  --open-dpo-count 2000

echo "── [3/5] Running Masked SFT (3 epochs) + RPO-DPO (1 epoch) ──"
python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset small --name "AION-0.3-155M-v2" --stage sft \
  --from-model "$PARENT_ID" --vocab-size "$VOCAB" --context-length "$CTX" \
  --batch-size 4 --grad-accum 4 --sft-epochs 3 --sft-lr 6e-5 \
  --grad-checkpoint --skip-build-corpus

SFT_ID=$(python -c "from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); print([m for m in AionModelStore(p.dir('models')).list() if m.get('stage')=='sft'][0]['id'])")
python scripts/train_aion_chat.py \
  --project "$PROJECT" --preset small --name "AION-0.3-155M-v2" --stage dpo \
  --from-model "$SFT_ID" --vocab-size "$VOCAB" --context-length "$CTX" \
  --batch-size 2 --dpo-epochs 1 --dpo-lr 6e-6 --skip-build-corpus

# Tag the newly trained DPO checkpoint as RAG-trained so public UI auto-enables Sovereign RAG
DPO_ID=$(python -c "import json; from pathlib import Path; from aion.engine import AionModelStore; from aion.workspace.store import ProjectStore; p=ProjectStore(Path('workspace')).open('$PROJECT'); store=AionModelStore(p.dir('models')); mid=store.list()[0]['id']; mf=p.dir('models')/mid/'manifest.json'; d=json.loads(mf.read_text(encoding='utf-8')); d.setdefault('params', {})['rag_trained']=True; d['description']='100% sovereign AionLM-small v2 (Paraphrase + Sovereign RAG + Self-Awareness SFT/DPO)'; mf.write_text(json.dumps(d, indent=2), encoding='utf-8'); print(mid)")
echo "Tagged $DPO_ID with rag_trained=True"

echo "── [4/5] Running Live 10-Prompt Investor Readiness Benchmark (with Sovereign RAG) ──"
python scripts/eval_aion_chat.py --project "$PROJECT" --model-id "$DPO_ID" --use-rag --max-new-tokens 128

echo "── [5/5] Packing SHA-256 verified bundle -> $OUT_BUNDLE ──"
python scripts/transfer_aion_lm.py pack --project "$PROJECT" --model-id "$DPO_ID" --out "$OUT_BUNDLE"
gzip -t "$OUT_BUNDLE"
echo "=== TRACK 1 POLISH COMPLETE: $OUT_BUNDLE ==="
