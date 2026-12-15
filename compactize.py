#!/usr/bin/env python3
"""Run a causal language model with optional low-bit weight quantization."""

import argparse


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Hugging Face model ID or local model directory")
    parser.add_argument("prompt", help="Text prompt to send to the model")
    parser.add_argument(
        "--quantization",
        choices=("4bit", "8bit", "none"),
        default="4bit",
        help="Weight quantization mode (default: 4bit)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--dtype",
        choices=("auto", "float16", "bfloat16"),
        default="auto",
        help="Weight dtype when quantization is disabled",
    )
    return parser


def model_loading_options(quantization, dtype, torch, bitsandbytes_config):
    options = {
        "device_map": "auto",
        "low_cpu_mem_usage": True,
        "attn_implementation": "sdpa",
    }

    if quantization == "none":
        options["dtype"] = {
            "auto": "auto",
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[dtype]
    elif quantization == "4bit":
        compute_dtype = torch.float32
        if torch.cuda.is_available():
            compute_dtype = (
                torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16
            )
        options["quantization_config"] = bitsandbytes_config(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    elif quantization == "8bit":
        options["quantization_config"] = bitsandbytes_config(load_in_8bit=True)

    return options


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.max_new_tokens < 1:
        raise SystemExit("--max-new-tokens must be greater than zero")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as error:
        raise SystemExit(
            "Missing inference dependencies. Install them with: "
            "python -m pip install -r requirements.txt"
        ) from error

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=False,
        **model_loading_options(
            args.quantization,
            args.dtype,
            torch,
            BitsAndBytesConfig,
        ),
    )
    model.eval()

    inputs = tokenizer(args.prompt, return_tensors="pt")
    inputs = inputs.to(model.get_input_embeddings().weight.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            use_cache=True,
        )

    response = tokenizer.decode(
        output[0, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
    print(response)


if __name__ == "__main__":
    main()
