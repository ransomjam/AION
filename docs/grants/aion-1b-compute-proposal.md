# Project AION — Free Compute Grant Proposal (`AION-1.0-1B`)

> Copy-pasteable technical proposal for **Google TPU Research Cloud (TRC)**, **NVIDIA Inception**, **AWS Activate**, **Google Cloud for Startups**, and **Microsoft for Startups**.

---

## 1. Project Title & One-Sentence Summary
**Project AION: An Open, 100% First-Party 1.2B-Parameter Bilingual (English/French) Conversational & Cybersecurity Language Model Built from Scratch for Offline Edge Deployment.**

## 2. Public Repository & Verified Engineering Readiness
- **Repository**: `https://github.com/ransomjam/AION` (branch `aion-0.1-training`)
- **Automated Test Contract**: **789+ passing unit & integration tests** covering our custom BPE tokenizer, autograd, attention/RoPE/KV-cache equivalence, FSDP/DDP pretraining, assistant-masked packed SFT, RPO-anchored DPO, BM25 RAG, local tool execution, and live SSE streaming web UI.
- **Zero External Base Weights**: Every tokenizer, model weight, checkpoint, and evaluation metric is trained strictly from random initialization with full provenance tracking and SHA-256 verification.

## 3. Proven Scaling Ladder (Real Measured Results Already Achieved)
Before requesting 1B-scale compute, we proved the complete end-to-end sovereign pipeline (`Tokenizer → Pretrain → Packed SFT → RPO-DPO → Evaluation`) on consumer/free T4 GPUs:

| Model (100% From Scratch) | Params | Pretraining Corpus | Val PPL | Out-of-Domain BPC | SFT Val Loss | DPO Pref Acc / Margin | Local CPU Inference |
|---|---:|---|---:|---:|---:|---:|---:|
| **`AION-Cyber-Specialist`** | 14.16M | FineWeb-Edu (180M tok) | 20.41 | **2.2515** | **1.711** | **73.04%** / `+2.156` | 23–33 tok/s |
| **`AION-STEM-Textbooks`** | 14.16M | Cosmopedia v2 (180M tok) | **9.16** | 2.5451 | 1.825 | 68.19% / `+1.041` | 23–33 tok/s |
| **`AION-0.2-Medium`** | 37M–48M | FineWeb-Edu + Cosmopedia (300M–700M tok) | *in progress* | — | — | — | ~8–12 tok/s |

## 4. Technical Plan for `AION-1.0-1B` (What the Grant Funds)
- **Architecture (`aion-lm-v1`, `flagship` preset)**: ~1.2B parameters (`d_model=2048`, 24 layers, 16 query heads / 4 KV heads GQA, `d_ff=5504` SwiGLU, RMSNorm, QK-Norm, RoPE, 4,096–8,192 context, 32,768 sovereign byte-level BPE vocab with atomic chat/reasoning/tool tokens).
- **Pretraining**: 25B–50B tokens of open-license educational web & synthetic textbook corpora (`FineWeb-Edu` + `Cosmopedia v2`) + curated bilingual English/French cybersecurity reference data (NVD CVEs, CISA KEV, MITRE ATT&CK, OWASP).
- **Post-Training**: 200k assistant-masked packed multi-turn SFT dialogues (`SmolTalk` + bilingual AION-Cyber threat reasoning) + 25k RPO-anchored DPO preference pairs (`UltraFeedback` + safety/refusal pairs).
- **Distributed Efficiency**: Native `bf16` FlashAttention (`SDPA`), FSDP sharding, Activation Checkpointing, Fused AdamW, atomic crash-safe step checkpointing (`scripts/train_aion_1b.sh`).

## 5. Social & Scientific Impact
- **Real-World Cyber Safety for Under-Served Regions**: Standard global LLMs poorly recognize regional mobile-money fraud (e.g. Cameroonian/Central African MTN MoMo / Orange Money SMS & WhatsApp bilingual French–English scams). `AION-1.0-1B` is engineered to run **privately offline** on laptops and mobile devices (via our companion **Camtinel** project) to protect users without sending private messages to third-party clouds.
- **Open Reproducible Research**: Full code, training recipes, BPC/perplexity benchmarks, and model cards published openly so other independent researchers can reproduce a sovereign 1B assistant from scratch.

## 6. Compute Request Estimate
- **Target**: **8× H100 (or equivalent Cloud TPU v4/v5e slice)** for **24–72 hours** (~200–600 GPU-hours, equivalent to ~\$500–\$1,800 in cloud credits).
- **Deliverables**: Public `AION-1.0-1B` weights, tokenizer, evaluation report (BPC, perplexity, MMLU-lite, bilingual scam-triage precision/recall), and reproducible training logs.

---

## Where to Apply Right Now (All \$0)
1. **Google TPU Research Cloud (TRC)**: https://sites.research.google/trc/
2. **NVIDIA Inception Program** (free GPU credits + cloud partner perks): https://www.nvidia.com/en-us/startups/
3. **Google Cloud for Startups / AWS Activate / Microsoft for Startups Founders Hub** (up to \$1k–\$25k+ starter GPU credits): apply under Project AION / Camtinel AI.
