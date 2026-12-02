#!/usr/bin/env python3
"""One-GPU smoke test for the FLUX.2 Qwen3-FP8 prompt encoder."""

from __future__ import annotations

import os
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file


PROMPT = (
    "Remove rain streaks from the reference image and restore a clean image. "
    "Preserve the exact content, geometry, identity, color, and texture."
)


def main() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Expose exactly GPU 0 for this focused smoke test")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("The smoke test requires exactly one visible CUDA GPU")

    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Torch: {torch.__version__}", flush=True)
    print(f"Transformers: {transformers.__version__}", flush=True)
    print("Loading Qwen encoder...", flush=True)

    from flux2.sampling import batched_prc_txt
    from flux2.text_encoder import Qwen3Embedder
    from transformers import AutoModelForCausalLM, AutoTokenizer, FineGrainedFP8Config

    device = torch.device("cuda:0")
    model_path = os.environ["QWEN3_MODEL_PATH"]
    # The pinned torch 2.7 environment has no compatible deep-gemm v2 binary.
    # Transformers' native dequantize path reconstructs the same checkpoint
    # weights in BF16 and avoids any runtime hub kernel dependency.  This is
    # deliberately used only once to freeze the two fixed prompt contexts.
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map=str(device),
        quantization_config=FineGrainedFP8Config(dequantize=True),
    )
    encoder = Qwen3Embedder.__new__(Qwen3Embedder)
    torch.nn.Module.__init__(encoder)
    encoder.model = model.eval().requires_grad_(False)
    encoder.tokenizer = AutoTokenizer.from_pretrained(model_path)
    encoder.max_length = 512
    with torch.inference_mode():
        encoded = encoder(["", PROMPT]).to(torch.bfloat16)
        contexts, context_ids = batched_prc_txt(encoded)

    print("QWEN_PROMPT_SMOKE_PASS", flush=True)
    print(f"contexts: {tuple(contexts.shape)} {contexts.dtype}", flush=True)
    print(f"context_ids: {tuple(context_ids.shape)} {context_ids.dtype}", flush=True)
    output = Path(
        os.environ.get(
            "QWEN3_PROMPT_CACHE_OUTPUT",
            "checkpoints/foundir_rain_flux2_prompt_context_v1.safetensors",
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "context": contexts[1:2].cpu().contiguous(),
            "context_ids": context_ids[1:2].cpu().contiguous(),
            "cfg_context": contexts.cpu().contiguous(),
            "cfg_ids": context_ids.cpu().contiguous(),
        },
        str(output),
    )
    print(f"QWEN_PROMPT_CACHE_SAVED {output}", flush=True)


if __name__ == "__main__":
    main()
