"""Tests for Step-2 core upgrades: no_grad, ignore_index loss, AdamW, KV cache."""

import unittest
import numpy as np

from aion.attention.attention import KVCache
from aion.gpt.config import GPTConfig
from aion.gpt.loss import CausalLanguageModelLoss
from aion.gpt.model import GPTModel
from aion.inference.config import GenerationConfig
from aion.inference.generator import Generator
from aion.nn.loss import CrossEntropyLoss
from aion.nn.ops import add, matmul
from aion.nn.optim import AdamW
from aion.nn.parameter import Parameter
from aion.nn.tensor import Tensor, is_grad_enabled, no_grad
from aion.tokenizers.bpe import ByteLevelBPETokenizer


class TestNoGrad(unittest.TestCase):
    def test_no_grad_disables_graph_and_restores(self):
        self.assertTrue(is_grad_enabled())
        a = Tensor(np.ones((2, 2)), requires_grad=True)
        b = Tensor(np.ones((2, 2)), requires_grad=True)
        with no_grad():
            self.assertFalse(is_grad_enabled())
            c = matmul(a, b)
            d = add(c, a)
            self.assertFalse(c.requires_grad)
            self.assertFalse(d.requires_grad)
            self.assertEqual(d._inputs, ())
        self.assertTrue(is_grad_enabled())
        e = add(a, b)
        self.assertTrue(e.requires_grad)


class TestMaskedCrossEntropy(unittest.TestCase):
    def test_ignore_index_masks_loss_and_grad(self):
        logits_arr = np.array([
            [2.0, 0.5, -1.0],
            [0.1, 1.5, 0.2],
            [-0.5, 0.3, 1.8],
        ], dtype=np.float32)

        # Compare masked [0, -100, 2] against unmasked slice [0, 2]
        t_masked = Tensor(logits_arr.copy(), requires_grad=True)
        loss_m = CrossEntropyLoss(ignore_index=-100)(t_masked, np.array([0, -100, 2]))
        loss_m.backward()

        t_slice = Tensor(logits_arr[[0, 2]].copy(), requires_grad=True)
        loss_s = CrossEntropyLoss()(t_slice, np.array([0, 2]))
        loss_s.backward()

        self.assertAlmostEqual(float(loss_m.data), float(loss_s.data), places=6)
        np.testing.assert_allclose(t_masked.grad[1], np.zeros(3), atol=1e-7)
        np.testing.assert_allclose(t_masked.grad[[0, 2]], t_slice.grad, atol=1e-6)

    def test_causal_lm_loss_ignore_index(self):
        logits = Tensor(np.ones((1, 4, 5), dtype=np.float32), requires_grad=True)
        targets = np.array([[-100, -100, 2, 4]])
        loss = CausalLanguageModelLoss(ignore_index=-100)(logits, targets)
        self.assertAlmostEqual(float(loss.data), float(np.log(5.0)), places=5)
        loss.backward()
        np.testing.assert_allclose(logits.grad[0, :2], 0.0, atol=1e-7)


class TestAdamW(unittest.TestCase):
    def test_decoupled_weight_decay_and_checkpoint(self):
        w2d = Parameter(np.ones((4, 4), dtype=np.float32), name="w")
        b1d = Parameter(np.ones((4,), dtype=np.float32), name="b")
        w2d.grad = np.zeros_like(w2d.data)
        b1d.grad = np.zeros_like(b1d.data)

        opt = AdamW([w2d, b1d], lr=0.1, weight_decay=0.5, decay_1d=False)
        opt.step()
        # With zero grad: 2-D weight decays by lr*wd = 0.05; 1-D bias untouched
        np.testing.assert_allclose(w2d.data, np.full((4, 4), 0.95), atol=1e-6)
        np.testing.assert_allclose(b1d.data, np.ones((4,)), atol=1e-6)

        scalars = opt.state_dict()
        arrays = opt.moment_arrays()
        opt2 = AdamW([w2d, b1d])
        opt2.load_state_dict(scalars, arrays)
        self.assertEqual(opt2._t, 1)
        self.assertAlmostEqual(opt2.weight_decay, 0.5)


class TestKVCacheEquivalence(unittest.TestCase):
    def test_kv_cache_matches_full_forward_and_generator(self):
        rng = np.random.default_rng(42)
        cfg = GPTConfig(vocab_size=64, d_model=32, n_heads=4, n_layers=2, d_ff=64, max_seq_len=32)
        model = GPTModel(cfg, rng=rng)
        model.eval()

        seq = np.array([[5, 12, 7, 3, 19, 8]], dtype=np.int32)
        with no_grad():
            full_logits, _ = model(seq)

            cache = KVCache()
            # Prefill first 4 tokens, then decode 1 by 1
            l_pre, _ = model(seq[:, :4], kv_cache=cache)
            l_4, _ = model(seq[:, 4:5], kv_cache=cache)
            l_5, _ = model(seq[:, 5:6], kv_cache=cache)

        np.testing.assert_allclose(l_pre.data, full_logits.data[:, :4, :], atol=1e-5)
        np.testing.assert_allclose(l_4.data, full_logits.data[:, 4:5, :], atol=1e-5)
        np.testing.assert_allclose(l_5.data, full_logits.data[:, 5:6, :], atol=1e-5)

        # Generator with KV cache produces exact same tokens as without KV cache
        tok = ByteLevelBPETokenizer()
        tok.train(["hello world aion chat"], vocab_size=265)
        cfg2 = GPTConfig(vocab_size=tok.vocab_size, d_model=32, n_heads=4, n_layers=2, d_ff=64, max_seq_len=64)
        model2 = GPTModel(cfg2, rng=np.random.default_rng(99))
        gen = Generator(model2, tok, eos_token_id=tok.eos_id)
        r_cached = gen.generate("hello", GenerationConfig(strategy="greedy", max_new_tokens=10, use_kv_cache=True))
        r_plain = gen.generate("hello", GenerationConfig(strategy="greedy", max_new_tokens=10, use_kv_cache=False))
        self.assertEqual(r_cached.generated_ids, r_plain.generated_ids)


if __name__ == "__main__":
    unittest.main()
