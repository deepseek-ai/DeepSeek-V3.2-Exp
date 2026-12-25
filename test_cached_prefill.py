"""CPU regression tests for cached chunks in the reference inference model."""
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import torch


def _identity_quant(x, block_size, scale_fmt):
    return x, x.new_ones(*x.shape[:-1], x.size(-1) // block_size)


def _index_scores(q, weights, k, scales):
    # Rank newer keys first. The real Indexer must still apply its causal mask.
    positions = torch.arange(k.size(1), dtype=torch.float32)
    return positions.expand(q.size(0), q.size(1), -1).clone()


def _load_reference():
    kernel = ModuleType("kernel")
    kernel.act_quant = _identity_quant
    kernel.fp8_index = _index_scores
    kernel.fp8_gemm = None  # Only float32 parameters are used.
    path = Path(__file__).resolve().parent / "inference" / "model.py"
    spec = spec_from_file_location("cached_prefill_reference", path)
    model = module_from_spec(spec)
    with patch.dict(sys.modules, {"kernel": kernel, spec.name: model}):
        spec.loader.exec_module(model)
    model.rotate_activation = lambda x: x  # Scores depend only on key positions.
    return model


class CachedPrefillTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = _load_reference()

    def _make_model(self, topk):
        args = self.reference.ModelArgs(
            dim=32, vocab_size=64, max_batch_size=2, max_seq_len=16,
            n_heads=2, n_layers=1, n_dense_layers=1, inter_dim=64,
            q_lora_rank=32, kv_lora_rank=128, qk_nope_head_dim=16,
            qk_rope_head_dim=16, v_head_dim=16, index_n_heads=2,
            index_head_dim=128, index_topk=topk,
        )
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(42)
            model = self.reference.Transformer(args).float().eval()
            for param in model.parameters():
                if param.ndim > 1:
                    param.normal_(0, 0.07)
        return model

    def _run(self, model, tokens, sizes):
        # Capture every position because forward returns only last-token logits.
        hidden = []
        hook = model.norm.register_forward_hook(
            lambda module, inputs, output: hidden.append(output[0].clone())
        )
        try:
            with patch.object(torch.distributed, "broadcast", return_value=None):
                start = 0
                for size in sizes:
                    logits = model(tokens[:, start:start + size], start)
                    start += size
                self.assertEqual(start, tokens.size(1))
        finally:
            hook.remove()
        return torch.cat(hidden, dim=1), logits

    def test_matches_full_prompt(self):
        tokens = torch.arange(12).reshape(2, 6)
        for topk in (2, 8):
            model = self._make_model(topk)
            expected = self._run(model, tokens, [6])
            for chunks in ([4, 2], [1, 2, 3], [2, 3, 1], [1] * 6):
                with self.subTest(topk=topk, chunks=chunks):
                    actual = self._run(model, tokens, chunks)
                    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    def test_cached_chunk_cannot_see_future_tokens(self):
        # Top-k includes all keys, even the masked future positions.
        model = self._make_model(8)
        tokens = torch.arange(6).reshape(1, 6)
        before, _ = self._run(model, tokens, [2, 4])
        tokens[:, -2:] += 10
        after, _ = self._run(model, tokens, [2, 4])
        torch.testing.assert_close(before[:, :4], after[:, :4], rtol=1e-4, atol=1e-5)
        self.assertFalse(torch.allclose(before[:, 4:], after[:, 4:]))


if __name__ == "__main__":
    unittest.main()
