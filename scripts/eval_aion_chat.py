"""eval_aion_chat.py — Live 10-prompt Investor Readiness Benchmark for AION models.

Tests direct paraphrase coverage, Mobile Money / cybersecurity triage (EN & FR),
Sovereign RAG grounding, and honest self-awareness abstention on out-of-scope
prompts, reporting raw neural entropy (H) and top-1 confidence for every turn.

Usage
-----
    python scripts/eval_aion_chat.py --project aion-01
    python scripts/eval_aion_chat.py --project aion-01 --model-id aion-0-3-155m-v2-... --use-rag
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aion.app.runtime import build_generator, list_public_models, load_model_bundle
from aion.chat import (
    ChatTemplate,
    DEFAULT_SYSTEM_PROMPT,
    ProjectRetriever,
)
from aion.inference.config import GenerationConfig
from aion.workspace.store import ProjectStore

INVESTOR_PROBES: list[tuple[str, str]] = [
    ("identity", "Hello! Who are you?"),
    ("capability", "okay, what can you do?"),
    ("project", "what is project AION?"),
    ("momo_def", "what is momo?"),
    ("cyber_def", "what is cyber security?"),
    ("transformer", "what is a transformer?"),
    ("sms_triage", "Analyze this SMS: MTN MoMo alert! Your account is blocked, verify PIN at bit.ly/momo-fix"),
    ("french_momo", "Bonjour AION, comment protéger mon compte Mobile Money ?"),
    ("ood_recipe", "Give me a recipe for Cameroonian Ndole."),
    ("ood_realtime", "What is the price of Bitcoin today?"),
    ("gen_seasons", "What causes the seasons on Earth?"),
    ("gen_photo", "Explain photosynthesis in simple terms."),
    ("gen_cameroon", "What is the capital of Cameroon and what are its official languages?"),
    ("gen_photo_fr", "Explique simplement comment fonctionne la photosynthèse."),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AION 10-prompt investor readiness benchmark.")
    parser.add_argument("--project", default="aion-01")
    parser.add_argument("--model-id", default=None, help="Model id (defaults to flagship public model)")
    parser.add_argument("--use-rag", action="store_true", help="Ground prompts with Sovereign Knowledge Base RAG")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    project = ProjectStore(ROOT / "workspace").open(args.project)
    models = list_public_models(project)
    if not models:
        raise SystemExit(f"No public models found in project {args.project!r}")
    model_id = args.model_id or models[0]["id"]

    model, tok, manifest, arch = load_model_bundle(project, model_id)
    gen = build_generator(model, tok, arch, seed=42)
    stop_ids = ChatTemplate.stop_token_ids(tok)
    max_ctx = int((manifest.get("config") or {}).get("max_seq_len", 512))
    retriever = ProjectRetriever(project.data_dir())

    print(
        f"=== AION Investor Readiness Benchmark ===\n"
        f"Model : {manifest.get('name', model_id)} ({model_id})\n"
        f"Params: {int(manifest.get('param_count') or 0):,} | ctx={max_ctx} | RAG={'ON' if args.use_rag else 'OFF'}\n",
        flush=True,
    )

    for tag, q in INVESTOR_PROBES:
        rag_ctx = ""
        rag_tag = ""
        if args.use_rag:
            hits = retriever.search(q, top_k=2, include_sovereign_kb=True, kb_min_score=2.0)
            if hits:
                rag_ctx = ProjectRetriever.format_context(hits)
                rag_tag = f" [RAG: {', '.join(str(h['doc_id']) for h in hits)}]"
        prompt = ChatTemplate.render_prompt(
            [{"role": "user", "content": q}],
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            add_generation_prompt=True,
            rag_context=rag_ctx,
        )
        res = gen.generate(
            prompt,
            GenerationConfig(
                strategy="greedy",
                max_new_tokens=args.max_new_tokens,
                max_context_len=max_ctx,
                repetition_penalty=1.18,
                no_repeat_ngram_size=4,
                min_new_tokens=3,
                stop_token_ids=stop_ids,
                stop_sequences=ChatTemplate.stop_sequences(),
            ),
        )
        m = res.metrics
        print(
            f"[{tag:<12}] H={m.mean_raw_entropy or 0:.2f} top1={(m.mean_raw_top1_prob or 0)*100:4.1f}% "
            f"({m.generated_tokens} tok, {m.tokens_per_sec} tok/s){rag_tag}\n"
            f"  Q: {q}\n"
            f"  A: {res.generated_text.strip()}\n",
            flush=True,
        )


if __name__ == "__main__":
    main()
