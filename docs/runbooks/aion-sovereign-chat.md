# Runbook — Building & Scaling a 100% Sovereign AION Chat AI

This runbook takes AION from a local CPU prototype to a genuinely conversational,
100% first-party AI assistant (**your own tokenizer, your own architecture, your
own weights trained from random initialization** — zero borrowed base models).

---

## Architecture (`aion-lm-v1`)

Implemented from scratch in `aion/engine/`:
- **Pre-norm RMSNorm** + **RoPE** (Rotary Position Embeddings)
- **Grouped-Query Attention (GQA)** with **QK-Norm** and FlashAttention (`SDPA`)
- **SwiGLU** feed-forward network + weight-tied LM head
- **Incremental KV Cache** for fast token-by-token SSE streaming
- **3-Stage Sovereign Alignment**: Pretraining → Assistant-Masked Chat SFT → Direct Preference Optimization (DPO)
- **Continuous Flywheel**: 👍/👎 ratings & ideal corrections in Inference Lab export straight back into `exports/flywheel_sft.jsonl` and `exports/flywheel_dpo.jsonl`

| Preset | Params | Context | Target Data | Hardware & Est. Cost | Purpose |
|---|---|---|---|---|---|
| `nano` | ~2.2M | 512 | Local corpus + chat | Laptop CPU (~2 min, \$0) | Live pipeline & UI verification |
| `micro` | ~18M | 1,024 | 50M–200M tokens | 1× RTX 4090 (~1–2h, <\$1) | Edge / Camtinel specialist |
| `small` (**AION-0.2**) | ~155M | 2,048 | 3B–6B tokens | 1× H100 or 4× 4090 (~12–24h, ~\$35–\$100) | First fluent from-scratch chat AI |
| `base` (**AION-1.0**) | ~500M | 4,096 | 30B–80B tokens | 8× H100 (~1–2 days, ~\$400–\$1,200) | High-capability sovereign assistant |
| `flagship` (**AION-1.0-1.2B**) | ~1.2B | 8,192 | 100B–250B tokens | 8× H100 (~3–5 days, ~\$1,500–\$3,500) | Flagship local sovereign LLM |

---

## 1. Local CPU Live Demo (\$0, ~2 minutes)

Run the full sovereign pipeline locally (`tokenizer` → `pretrain` → `sft` → `dpo`):

```bash
python scripts/train_aion_chat.py --preset nano
```

Start the AION Research OS and open the live ChatGPT-style UI:

```bash
python -m aion.app
```

Open `http://127.0.0.1:7071/`, click **`aion-01`**, then enter:
- **Inference Lab**: live SSE token streaming, Stop button, multi-turn thread history, Project RAG grounding (`📚 RAG`), safe local tools (`🛠 Tools`), Thinking trace (`🧠 Think`), and 👍/👎 DPO feedback capture.
- **Evaluation Lab**: measure **Bits-Per-Character (BPC)** & perplexity on project datasets, and run **Side-by-Side Model Arena** comparisons (e.g., Base vs. SFT vs. DPO checkpoints!).

---

## 2. Scaling to AION-0.2 (~155M Params) on RunPod

### Step A — Prepare Multi-Billion-Token Shards (on the GPU pod)
Install PyTorch + `datasets` on your RunPod CUDA image (`PyTorch 2.x / CUDA 12.x`), train your sovereign 16k chat tokenizer, and tokenize open-license educational/code corpora (e.g. `HuggingFaceFW/fineweb-edu`, `HuggingFaceTB/cosmopedia`, plus `aion-cyber`) into flat `uint16` `.bin` shards in `/workspace/shards/`:

```bash
python scripts/train_aion_chat.py --preset small --stage tokenizer --vocab-size 16384
```

### Step B — Pretrain → SFT → DPO in `bf16` + FlashAttention
Single GPU (1× H100 80GB or 1× RTX 4090 24GB):

```bash
tmux new -s aion
python scripts/train_aion_chat.py \
  --preset small \
  --shards-dir /workspace/shards \
  --pretrain-steps 25000 \
  --compile \
  --resume 2>&1 | tee train_aion02.log
```

Multi-GPU DDP (e.g., 4× or 8× H100):

```bash
torchrun --nproc_per_node=8 scripts/train_aion_chat.py \
  --preset base \
  --shards-dir /workspace/shards \
  --pretrain-steps 60000 \
  --compile \
  --resume 2>&1 | tee train_aion10.log
```

### Step C — Bring the Model Home & Chat Locally
Because `AionModelStore` saves weights as zero-pickle device-neutral `.npz` archives under `workspace/projects/aion-01/models/<model_id>/`, copying that folder (and its tokenizer folder) back to your laptop makes the trained model appear immediately in Inference Lab and Evaluation Lab with zero conversion!

---

## 3. Continuous Improvement Flywheel

1. Chat with your model in **Inference Lab**.
2. Click **👍** on great responses and **👎** on weak responses (typing the ideal reply into the inline teaching box).
3. Click **Export SFT / DPO Flywheel** in the sidebar.
4. Re-run `python scripts/build_chat_corpus.py` — it automatically merges `flywheel_sft.jsonl` and `flywheel_dpo.jsonl` into your next post-training dataset.
5. Run `python scripts/train_aion_chat.py --stage sft --from-model <MODEL_ID>` followed by `--stage dpo` and compare the new checkpoint against the old one in **Evaluation Lab → Side-by-Side Arena**.
