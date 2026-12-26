"""Unit tests for aion.chat (templates, sessions/flywheel, RAG, tools)."""

import tempfile
import unittest
from pathlib import Path

from aion.chat import (
    ChatTemplate,
    ConversationStore,
    ProjectRetriever,
    ToolRegistry,
    analyze_indicators,
    safe_calculate,
)
from aion.datasets.store import DatasetStore
from aion.engine.posttrain import IGNORE_INDEX
from aion.tokenizers.bpe import ByteLevelBPETokenizer, CHAT_SPECIAL_TOKENS


class TestChatTemplate(unittest.TestCase):
    def setUp(self):
        self.tok = ByteLevelBPETokenizer()
        self.tok.train(
            ["You are AION.", "Hello AION!", "I am AION, built from scratch."],
            vocab_size=290,
            extra_specials=CHAT_SPECIAL_TOKENS,
        )

    def test_render_and_parse_thinking_and_tools(self):
        prompt = ChatTemplate.render_prompt(
            [{"role": "user", "content": "What is 2+2?"}],
            system_prompt="Be concise.",
            enable_thinking=True,
        )
        self.assertIn("<|system|>Be concise.<|eot|>", prompt)
        self.assertTrue(prompt.endswith("<|assistant|><|think|>"))

        parsed = ChatTemplate.parse_assistant_output(
            "Let me compute.<|/think|><|tool|>{\"name\":\"calculator\",\"arguments\":{\"expression\":\"2+2\"}}<|/tool|>The answer is 4.<|eot|>",
            started_in_think=True,
        )
        self.assertEqual(parsed["thinking"], "Let me compute.")
        self.assertEqual(parsed["content"], "The answer is 4.")
        self.assertEqual(parsed["tool_calls"][0]["name"], "calculator")

    def test_sft_loss_masking_and_dpo_pair(self):
        msgs = [
            {"role": "system", "content": "You are AION."},
            {"role": "user", "content": "Hello AION!"},
            {"role": "assistant", "content": "I am AION, built from scratch."},
        ]
        ex = ChatTemplate.encode_sft_example(msgs, self.tok, max_seq_len=128)
        self.assertIsNotNone(ex)
        # Prefix targets must be masked with IGNORE_INDEX
        self.assertEqual(ex.target_ids[0], IGNORE_INDEX)
        # Final target must be <|eot|>
        self.assertEqual(ex.target_ids[-1], self.tok.token_to_id("<|eot|>"))
        # Only assistant tokens are unmasked
        unmasked = [t for t in ex.target_ids if t != IGNORE_INDEX]
        self.assertEqual(self.tok.decode(unmasked, skip_special_tokens=True), "I am AION, built from scratch.")

        pair = ChatTemplate.encode_dpo_pair(
            msgs[:2], "I am AION, built from scratch.", "Unknown.", self.tok
        )
        self.assertIsNotNone(pair)
        self.assertEqual(pair.chosen_target_ids[0], IGNORE_INDEX)
        self.assertEqual(pair.rejected_target_ids[0], IGNORE_INDEX)


class TestSessionsRagAndTools(unittest.TestCase):
    def test_session_lifecycle_and_flywheel_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ConversationStore(Path(tmp))
            s = store.create(model_id="aion-nano")
            store.append_message(s["id"], {"role": "user", "content": "Explain phishing briefly"})
            store.append_message(s["id"], {"role": "assistant", "content": "Phishing tricks users into revealing credentials."})
            store.set_feedback(s["id"], 1, "up")

            store.append_message(s["id"], {"role": "user", "content": "Is this SMS safe?"})
            store.append_message(s["id"], {"role": "assistant", "content": "Yes maybe."})
            store.set_feedback(s["id"], 3, "down", ideal_reply="No — never share a PIN via SMS links.")

            loaded = store.get(s["id"])
            self.assertTrue(loaded["title"].startswith("Explain phishing"))
            fly = store.export_flywheel()
            self.assertEqual(fly["sft_count"], 2)
            self.assertEqual(fly["dpo_count"], 1)
            self.assertEqual(fly["dpo"][0]["chosen"], "No — never share a PIN via SMS links.")

    def test_rag_and_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_store = DatasetStore(Path(tmp))
            ds = ds_store.create("cyber-notes")
            ds.add_document("MTN MoMo never asks for your PIN over SMS or shortened bit.ly links.")
            ds.add_document("Baking bread requires flour, water, yeast, and salt.")

            retriever = ProjectRetriever(Path(tmp))
            hits = retriever.search("MTN MoMo PIN SMS", top_k=2)
            self.assertEqual(len(hits), 1)
            self.assertIn("MTN MoMo", hits[0]["excerpt"])

            reg = ToolRegistry(retriever=retriever)
            self.assertEqual(reg.execute("calculator", {"expression": "(12 + 8) * 3"})["result"], 60)
            self.assertIn("error", safe_calculate("__import__('os').system('echo hi')"))
            ind = analyze_indicators("URGENT: Your account is blocked! Verify PIN at bit.ly/verify-now")
            self.assertEqual(ind["heuristic_risk"], "High")
            self.assertEqual(ind["shortened_links"], ["bit.ly/verify-now"])
            self.assertEqual(len(reg.execute("search_project", {"query": "MoMo PIN"})["hits"]), 1)


if __name__ == "__main__":
    unittest.main()
