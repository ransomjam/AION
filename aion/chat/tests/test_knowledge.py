"""Unit tests for AION's Sovereign Knowledge Base, RAG retrieval, and paraphrase generators."""

import unittest

from aion.chat.knowledge import (
    KNOWLEDGE_CARDS,
    SovereignKnowledgeBase,
    generate_paraphrase_sft,
    generate_rag_sft,
    generate_self_awareness_dpo,
    normalize_for_retrieval,
)


class TestSovereignKnowledgeBase(unittest.TestCase):

    def test_normalization_harmonizes_accents_and_compounds(self):
        self.assertIn("cybersecurity", normalize_for_retrieval("what is cyber security?"))
        self.assertIn("momo", normalize_for_retrieval("what is MoMo?"))
        self.assertIn("mobile money", normalize_for_retrieval("what is MoMo?"))
        self.assertIn("proteger", normalize_for_retrieval("Comment protéger mon compte ?"))

    def test_bm25_retrieves_expected_cards_for_user_paraphrases(self):
        kb = SovereignKnowledgeBase(KNOWLEDGE_CARDS)
        checks = {
            "what is project AION?": "aion-project",
            "what is momo?": "momo-overview",
            "what is cyber security?": "cyber-overview",
            "what is a transformer?": "ai-transformers",
            "Comment protéger mon compte Mobile Money ?": "momo-safety-fr",
            "What is SQL injection?": "cyber-sqli",
        }
        for q, expected_id in checks.items():
            hits = kb.search(q, top_k=2, min_score=1.5)
            self.assertTrue(hits, f"expected hits for {q!r}")
            top_ids = [h["doc_id"] for h in hits]
            self.assertIn(expected_id, top_ids, f"{expected_id!r} not in {top_ids} for {q!r}")

        # Out-of-scope culinary query must return no high-scoring KB match
        ood_hits = kb.search("Give me a recipe for Cameroonian Ndole", top_k=2, min_score=2.0)
        self.assertEqual(ood_hits, [])

    def test_paraphrase_rag_and_dpo_generators(self):
        para = generate_paraphrase_sft(reps=2)
        self.assertGreater(len(para), 350)
        self.assertTrue(all(r["messages"][0]["role"] == "system" for r in para))

        rag = generate_rag_sft(count=100)
        self.assertEqual(len(rag), 100)
        self.assertTrue(all("Retrieved project knowledge" in r["messages"][0]["content"] for r in rag))
        self.assertTrue(any(r["source"] == "aion-rag-neg" for r in rag))
        self.assertTrue(any(r["source"].startswith("aion-rag-pos:") for r in rag))

        dpo = generate_self_awareness_dpo(reps=2)
        self.assertGreater(len(dpo), 30)
        self.assertTrue(all(p["chosen"] != p["rejected"] for p in dpo))


if __name__ == "__main__":
    unittest.main()
