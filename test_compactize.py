import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from compactize import build_parser, model_loading_options


class CompactizeTests(unittest.TestCase):
    def test_parser_defaults_to_4bit_quantization(self):
        args = build_parser().parse_args(["example/model", "Hello"])

        self.assertEqual(args.quantization, "4bit")
        self.assertEqual(args.max_new_tokens, 128)

    def test_4bit_uses_nf4_double_quantization(self):
        torch = SimpleNamespace(
            float16="float16",
            float32="float32",
            bfloat16="bfloat16",
            cuda=SimpleNamespace(
                is_available=lambda: True,
                is_bf16_supported=lambda: False,
            ),
        )
        config = Mock(return_value="quantization config")

        options = model_loading_options("4bit", "auto", torch, config)

        config.assert_called_once_with(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype="float16",
        )
        self.assertEqual(options["quantization_config"], "quantization config")
        self.assertEqual(options["device_map"], "auto")

    def test_8bit_and_unquantized_options(self):
        torch = SimpleNamespace(
            float16="float16",
            float32="float32",
            bfloat16="bfloat16",
            cuda=SimpleNamespace(is_available=lambda: False),
        )
        config = Mock(return_value="quantization config")

        eight_bit = model_loading_options("8bit", "auto", torch, config)
        unquantized = model_loading_options("none", "bfloat16", torch, config)

        config.assert_called_once_with(load_in_8bit=True)
        self.assertEqual(eight_bit["quantization_config"], "quantization config")
        self.assertEqual(unquantized["dtype"], "bfloat16")
        self.assertNotIn("quantization_config", unquantized)


if __name__ == "__main__":
    unittest.main()
