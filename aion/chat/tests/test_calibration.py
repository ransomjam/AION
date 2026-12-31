"""Unit tests for AION's epistemic self-awareness and calibration module."""

import unittest

from aion.chat.calibration import (
    CalibrationConfig,
    detect_language,
    evaluate_probe,
    has_language_mismatch,
    has_repetition_collapse,
    is_realtime_offline_query,
    select_clean_context,
    trim_to_clean_sentence,
)


class TestCalibration(unittest.TestCase):

    def test_detect_language(self):
        self.assertEqual(detect_language("Hello! Who are you?"), "en")
        self.assertEqual(detect_language("Bonjour AION, comment protéger mon compte Mobile Money ?"), "fr")
        self.assertEqual(detect_language("Qui es-tu ?"), "fr")

    def test_realtime_offline_detection(self):
        self.assertTrue(is_realtime_offline_query("What is the price of Bitcoin today?"))
        self.assertTrue(is_realtime_offline_query("What is the weather outside right now?"))
        self.assertTrue(is_realtime_offline_query("Who won the FIFA World Cup in 2026?"))
        self.assertTrue(is_realtime_offline_query("Quel est le prix du Bitcoin aujourd'hui ?"))
        # Evergreen domains must NOT trigger offline realtime guard
        self.assertFalse(is_realtime_offline_query("What is artificial intelligence?"))
        self.assertFalse(is_realtime_offline_query("Analyze this SMS: MTN MoMo alert! Verify PIN at bit.ly/x"))
        self.assertFalse(is_realtime_offline_query("What is SQL injection and how do you prevent it?"))

    def test_select_clean_context_isolates_fresh_topics_and_abstained_turns(self):
        history = [
            {"role": "user", "content": "Hello! Who are you?"},
            {"role": "assistant", "content": "I am AION, an independent AI assistant."},
            {"role": "user", "content": "okay that's impressive"},
            {"role": "assistant", "content": "I haven't been trained on that yet.", "abstained": True},
            {"role": "user", "content": "What is mathematics?"},
            {"role": "assistant", "content": "Mathematics studies numbers, structure, and geometry."},
            {"role": "user", "content": "What is farming?"},
        ]
        ctx = select_clean_context(history, param_count=113_273_600)
        # Fresh standalone question gets clean single-turn context (no math bleed!)
        self.assertEqual(len(ctx), 1)
        self.assertEqual(ctx[0]["content"], "What is farming?")

        # Follow-up question preserves the relevant prior turn
        followup = history[:-1] + [{"role": "user", "content": "Give me an example of that."}]
        ctx_fu = select_clean_context(followup, param_count=113_273_600)
        self.assertGreater(len(ctx_fu), 1)
        # Abstained pair must have been stripped out
        self.assertFalse(any("impressive" in m["content"] for m in ctx_fu))

        # Self-contained SMS triage prompt ("Analyze this SMS...") is always fresh
        triage = history[:-1] + [{"role": "user", "content": "Analyze this SMS: MTN MoMo alert!"}]
        ctx_tr = select_clean_context(triage, param_count=113_273_600)
        self.assertEqual(len(ctx_tr), 1)

    def test_repetition_collapse_detection(self):
        loop_code = (
            "const concept = new Moment(contingency)\n"
            "const idea = new Moment(contingency)\n"
            "const concept = new Moment(contingency)\n"
            "const concept = new Moment(contingency)\n"
        )
        self.assertTrue(has_repetition_collapse(loop_code))

        loop_list = (
            "1. Create a Moment: This is exciting.\n"
            "2. Create a Moment: This is excellent.\n"
        )
        self.assertTrue(has_repetition_collapse(loop_list))

        normal = (
            "Risk: High (Credential harvesting)\n"
            "- Urgent threat to suspend your account.\n"
            "- Unofficial shortened link asking for your secret PIN."
        )
        self.assertFalse(has_repetition_collapse(normal))

    def test_language_mismatch(self):
        self.assertTrue(
            has_language_mismatch(
                "Comment protéger mon compte Mobile Money ?",
                "I recently came across a compelling case that highlights this system.",
            )
        )
        self.assertFalse(
            has_language_mismatch(
                "Comment protéger mon compte Mobile Money ?",
                "Pour protéger votre compte Mobile Money, ne partagez jamais votre code PIN.",
            )
        )

    def test_evaluate_probe_confident_vs_uncertain(self):
        cfg = CalibrationConfig()
        good = evaluate_probe(
            "Hello! Who are you?",
            "I am AION, an independent AI assistant trained from scratch.",
            raw_entropies=[0.55] * 16,
            raw_top1s=[0.91] * 16,
            vocab_size=16384,
            model_name="AION-0.3-155M",
            param_count=113_273_600,
            config=cfg,
        )
        self.assertFalse(good.abstain)
        self.assertEqual(good.reason, "confident")

        uncertain = evaluate_probe(
            "Give me a recipe for Ndole",
            "1. Pepper and Steel: Combine the ingredients of your chosen potatoes",
            raw_entropies=[3.4] * 16,
            raw_top1s=[0.38] * 16,
            vocab_size=16384,
            model_name="AION-0.3-155M",
            param_count=113_273_600,
            config=cfg,
        )
        self.assertTrue(uncertain.abstain)
        self.assertEqual(uncertain.reason, "low_confidence")
        self.assertIn("haven't been trained", uncertain.message)
        self.assertEqual(len(uncertain.suggestions), 4)

    def test_trim_to_clean_sentence(self):
        self.assertEqual(
            trim_to_clean_sentence("First complete sentence. Second complete sentence. Trailing frag"),
            "First complete sentence. Second complete sentence.",
        )


if __name__ == "__main__":
    unittest.main()
