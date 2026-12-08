"""Unit tests for the real IdeaEncoder -> IdeaRVQ path.

Run from the repository root:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

import torch

from neuralese.runtime import (
    NeuraleseConfig,
    build_model,
    decode_codes,
    encode_text,
    load_tokenizer,
    parse_codes,
)


class QuantizerPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = load_tokenizer("bytes")
        cls.config = NeuraleseConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            codebook_size=16,
            num_quantizers=3,
            compress_ratio=4,
            vocab_size=cls.tokenizer.vocab_size,
            query_token_id=cls.tokenizer.query_token_id,
            pad_token_id=cls.tokenizer.pad_token_id,
            seed=0,
        )
        cls.model = build_model(cls.config, cls.tokenizer, device="cpu", seed=0)

    def test_encode_produces_real_non_negative_codes(self):
        result = encode_text(
            self.model,
            self.config,
            self.tokenizer,
            "The residual stream carries more than tokens.",
            device="cpu",
        )
        valid = result.valid_mask[0]
        self.assertTrue(bool(valid.any()))
        valid_codes = result.codes[0][valid]
        self.assertTrue(bool((valid_codes >= 0).all()), "valid query steps must have real codes")
        self.assertTrue(bool((valid_codes < self.config.codebook_size).all()))

    def test_decode_matches_straight_through_quantized_output(self):
        result = encode_text(
            self.model,
            self.config,
            self.tokenizer,
            "Quantization should be reversible in latent space.",
            device="cpu",
        )
        decoded = decode_codes(self.model, result.codes[0])
        max_error = (decoded - result.quantized).abs().max().item()
        self.assertLess(max_error, 1e-5)

    def test_padding_codes_decode_to_zero(self):
        codes = torch.tensor([[[1, 2, 3], [-1, -1, -1]]], dtype=torch.long)
        decoded = self.model.decode(codes)
        self.assertTrue(torch.allclose(decoded[0, 1], torch.zeros_like(decoded[0, 1])))

    def test_codebook_initialization_uses_unit_scale(self):
        std = self.model.quantizer.embeddings.std().item()
        self.assertGreater(std, 0.5)
        self.assertLess(std, 1.5)

    def test_data_aware_initialization_matches_activation_scale(self):
        data = torch.randn(8, self.config.hidden_size) * 3.0
        self.model.quantizer.initialize_from_data(data)
        mean_norm = self.model.quantizer.embeddings[0].norm(dim=-1).mean().item()
        expected = data.norm(dim=-1).mean().item()
        self.assertAlmostEqual(mean_norm, expected, delta=0.5)

    def test_dead_code_reset_assigns_new_vectors(self):
        quantizer = self.model.quantizer
        before = quantizer.embeddings[0].clone()
        quantizer.ema_cluster_size[0].zero_()
        sample = torch.randn(10, self.config.hidden_size)
        reset = quantizer._reset_unused_embeddings(threshold=0.01, sample=sample)
        self.assertGreater(reset, 0)
        self.assertFalse(torch.equal(before, quantizer.embeddings[0]))

    def test_parse_codes_validates_shape_and_range(self):
        codes = parse_codes("1,2,3,4,5,6", num_quantizers=3, codebook_size=16)
        self.assertEqual(tuple(codes.shape), (2, 3))
        with self.assertRaises(Exception):
            parse_codes("1,2", num_quantizers=3, codebook_size=16)
        with self.assertRaises(Exception):
            parse_codes("99,1,1", num_quantizers=3, codebook_size=16)


if __name__ == "__main__":
    unittest.main()
