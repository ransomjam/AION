"""Unit tests for the sovereign aion.engine package."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from aion.engine import (
    AionGenerator,
    AionLM,
    AionLMConfig,
    AionModelStore,
    AionPretrainer,
    DPOConfig,
    DPOPair,
    DPOTrainer,
    IGNORE_INDEX,
    PretrainConfig,
    SFTConfig,
    SFTExample,
    SFTTrainer,
    TokenStream,
    TorchKVCache,
    compute_grpo_advantages,
    preset_config,
)
from aion.inference.config import GenerationConfig
from aion.inference.streaming import CollectingCallback
from aion.tokenizers.bpe import ByteLevelBPETokenizer, CHAT_SPECIAL_TOKENS


class TestAionLMArchitecture(unittest.TestCase):
    def test_presets_validate_and_param_estimate_exact(self):
        cfg = preset_config("nano", vocab_size=320)
        model = AionLM(cfg, seed=7)
        self.assertEqual(model.param_count(), cfg.estimate_params())
        for name in ("micro", "small", "base", "flagship"):
            c = preset_config(name, vocab_size=4096)
            self.assertGreater(c.estimate_params(), 1_000_000)

    def test_kv_cache_matches_full_forward(self):
        cfg = AionLMConfig(
            vocab_size=128, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
            d_ff=128, max_seq_len=64, qk_norm=True, tie_weights=True,
        )
        model = AionLM(cfg, seed=13)
        model.eval()

        seq = torch.tensor([[4, 15, 22, 9, 31, 7, 18]], dtype=torch.long)
        with torch.inference_mode():
            full_logits, _ = model(seq)

            cache = TorchKVCache()
            l_pre, _ = model(seq[:, :4], kv_cache=cache)
            l_4, _ = model(seq[:, 4:5], kv_cache=cache)
            l_5, _ = model(seq[:, 5:6], kv_cache=cache)
            l_6, _ = model(seq[:, 6:7], kv_cache=cache)

        torch.testing.assert_close(l_pre, full_logits[:, :4, :], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(l_4, full_logits[:, 4:5, :], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(l_5, full_logits[:, 5:6, :], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(l_6, full_logits[:, 6:7, :], atol=1e-4, rtol=1e-4)

    def test_store_save_load_roundtrip_and_resize_vocab(self):
        cfg = AionLMConfig(
            vocab_size=100, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=32
        )
        model = AionLM(cfg, seed=5)
        model.eval()
        x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        with torch.inference_mode():
            logits_before, _ = model(x)

        with tempfile.TemporaryDirectory() as tmp:
            store = AionModelStore(Path(tmp))
            manifest = store.save(model, name="AION Test", stage="pretrain", metrics={"final_loss": 2.5})
            self.assertEqual(manifest["architecture"], "aion-lm-v1")
            self.assertEqual(len(store.list()), 1)

            loaded = store.load(manifest["id"])
            with torch.inference_mode():
                logits_after, _ = loaded(x)
            torch.testing.assert_close(logits_before, logits_after, atol=1e-6, rtol=1e-6)

            loaded.resize_vocab(110)
            self.assertEqual(loaded.cfg.vocab_size, 110)
            self.assertEqual(loaded.tok_emb.weight.shape[0], 110)


class TestAionGeneratorAndTraining(unittest.TestCase):
    def setUp(self):
        self.tok = ByteLevelBPETokenizer()
        self.tok.train(
            [
                "AION is an independent sovereign AI assistant.",
                "Hello! How can I help you today?",
                "Security alert: never share your PIN or OTP code.",
            ],
            vocab_size=300,
            extra_specials=CHAT_SPECIAL_TOKENS,
        )
        self.cfg = AionLMConfig(
            vocab_size=self.tok.vocab_size,
            d_model=48,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            d_ff=96,
            max_seq_len=64,
        )

    def test_generator_cached_equals_uncached_and_cancels(self):
        model = AionLM(self.cfg, seed=21)
        gen = AionGenerator(model, self.tok, eos_token_id=self.tok.eos_id)
        r1 = gen.generate("Hello", GenerationConfig(strategy="greedy", max_new_tokens=10, use_kv_cache=True))
        r2 = gen.generate("Hello", GenerationConfig(strategy="greedy", max_new_tokens=10, use_kv_cache=False))
        self.assertEqual(r1.generated_ids, r2.generated_ids)

        class StopAfterThree(CollectingCallback):
            def should_stop(self) -> bool:
                return len(self.token_ids) >= 3

        cb = StopAfterThree()
        r3 = gen.generate("Hello", GenerationConfig(strategy="greedy", max_new_tokens=20), callback=cb)
        self.assertEqual(len(r3.generated_ids), 3)
        self.assertEqual(r3.metrics.stopped_by, "cancelled")

    def test_pretrain_sft_dpo_pipeline_end_to_end(self):
        model = AionLM(self.cfg, seed=42)
        corpus_ids = np.array(
            self.tok.encode("AION is an independent sovereign AI assistant. " * 20),
            dtype=np.int64,
        )
        stream = TokenStream(corpus_ids, context_length=16, seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            pre = AionPretrainer(
                model,
                stream,
                val_stream=stream,
                config=PretrainConfig(
                    context_length=16, batch_size=4, max_steps=15,
                    learning_rate=3e-3, warmup_steps=3, eval_every=15,
                    eval_batches=2, checkpoint_every=15, precision="fp32",
                ),
                checkpoint_dir=Path(tmp),
            )
            pre_metrics = pre.train()
            self.assertLess(pre_metrics["final_loss"], pre_metrics["initial_loss"])
            self.assertTrue((Path(tmp) / "latest.pt").is_file())

        # SFT with masked prompt tokens
        prompt_ids = self.tok.encode("<|user|>Who are you?<|eot|><|assistant|>")
        reply_ids = self.tok.encode("I am AION.<|eot|>")
        full = prompt_ids + reply_ids
        inp = full[:-1]
        tgt = [IGNORE_INDEX] * (len(prompt_ids) - 1) + reply_ids
        sft = SFTTrainer(
            model,
            [SFTExample(inp, tgt)] * 8,
            pad_id=self.tok.pad_id,
            config=SFTConfig(epochs=6, batch_size=4, learning_rate=5e-3, max_seq_len=64, precision="fp32"),
        )
        sft_metrics = sft.train()
        self.assertLess(sft_metrics["final_loss"], sft_metrics["initial_loss"])

        # DPO prefers chosen over rejected
        bad_reply = self.tok.encode("I do not know.<|eot|>")
        bad_full = prompt_ids + bad_reply
        bad_inp = bad_full[:-1]
        bad_tgt = [IGNORE_INDEX] * (len(prompt_ids) - 1) + bad_reply
        dpo = DPOTrainer(
            model,
            [DPOPair(inp, tgt, bad_inp, bad_tgt)] * 4,
            pad_id=self.tok.pad_id,
            config=DPOConfig(epochs=4, batch_size=4, learning_rate=2e-3, beta=0.2, precision="fp32"),
        )
        dpo_metrics = dpo.train()
        self.assertGreater(dpo_metrics["final_reward_margin"], 0.0)
        self.assertGreaterEqual(dpo_metrics["final_preference_accuracy"], 0.5)

    def test_grpo_advantages_zero_mean(self):
        adv = compute_grpo_advantages([0.0, 0.5, 1.0, 1.0])
        self.assertAlmostEqual(float(adv.mean()), 0.0, places=5)
        self.assertGreater(adv[-1], adv[0])

    def test_pack_sft_preserves_eot_stop_targets(self):
        from aion.engine.posttrain import pack_sft_examples
        eot = 7
        ex1 = SFTExample([1, 2, 3], [IGNORE_INDEX, 3, eot])
        ex2 = SFTExample([4, 5, 6], [IGNORE_INDEX, 6, eot])
        packed = pack_sft_examples([ex1, ex2], max_seq_len=16)
        self.assertEqual(len(packed), 1)
        # Both conversations keep their <|eot|> stop target unmasked; separator between them is masked
        self.assertEqual(packed[0].target_ids.count(eot), 2)
        self.assertEqual(packed[0].input_ids[3], eot)
        self.assertEqual(packed[0].target_ids[3], IGNORE_INDEX)

    def test_grad_checkpoint_and_eot_loss_weighting(self):
        model = AionLM(self.cfg, seed=31)
        prompt_ids = self.tok.encode("<|user|>Hello<|eot|><|assistant|>")
        reply_ids = self.tok.encode("Hi there!<|eot|>")
        full = prompt_ids + reply_ids
        ex = SFTExample(full[:-1], [IGNORE_INDEX] * (len(prompt_ids) - 1) + reply_ids)
        trainer = SFTTrainer(
            model, [ex] * 4, pad_id=self.tok.pad_id, eot_id=self.tok.eot_id,
            config=SFTConfig(
                epochs=4, batch_size=2, learning_rate=5e-3, max_seq_len=64,
                eot_loss_weight=3.0, grad_checkpoint=True, precision="fp32",
            ),
        )
        m = trainer.train()
        self.assertLess(m["final_loss"], m["initial_loss"])


if __name__ == "__main__":
    unittest.main()
