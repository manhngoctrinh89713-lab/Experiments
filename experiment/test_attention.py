"""Verify that PASTA changes selected head probabilities during prefill and decode."""

import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from attention import steer, token_positions


class AttentionTests(unittest.TestCase):
    def test_distinct_character_positions_and_overlap(self):
        offsets = [(0, 0), (0, 3), (3, 4), (4, 7), (7, 10)]
        self.assertEqual(token_positions(offsets, [(4, 7), (5, 7)]), [3])
        with self.assertRaises(ValueError):
            token_positions(offsets, [(10, 11)])

    def test_eager_attention_and_cache(self):
        families = [(LlamaConfig, LlamaForCausalLM), (Qwen3Config, Qwen3ForCausalLM)]
        for config_type, model_type in families:
            with self.subTest(family=model_type.__name__):
                config = config_type(vocab_size=32, hidden_size=16, intermediate_size=32,
                                     num_hidden_layers=2, num_attention_heads=2,
                                     num_key_value_heads=1, head_dim=8, pad_token_id=0)
                config._attn_implementation = "eager"
                torch.manual_seed(7)
                model = model_type(config).eval()
                inputs = torch.tensor([[1, 3, 4, 5]])
                with torch.inference_mode():
                    original = model(inputs, output_attentions=True)
                    with steer(model, {0: [0]}, [1], 0.1):
                        focused = model(inputs, output_attentions=True, use_cache=True)
                        decode = model(torch.tensor([[6]]), past_key_values=focused.past_key_values,
                                       output_attentions=True, use_cache=True)
                        generated = model.generate(inputs, max_new_tokens=2, eos_token_id=None)
                    restored = model(inputs, output_attentions=True)
                a = original.attentions[0]
                b = focused.attentions[0]
                torch.testing.assert_close(b[0, 0, -1, 1] / b[0, 0, -1, 0],
                                           10 * a[0, 0, -1, 1] / a[0, 0, -1, 0])
                torch.testing.assert_close(a[0, 1], b[0, 1])
                self.assertEqual(b[0, 0, 0, 1].item(), 0.0)
                self.assertEqual(decode.attentions[0].shape[-1], 5)
                self.assertEqual(generated.shape[-1], 6)
                torch.testing.assert_close(a, restored.attentions[0])


if __name__ == "__main__":
    unittest.main()
