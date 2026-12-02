#!/usr/bin/env python3
"""Evaluate frozen Rain FLUX LoRA with matched 1/2/4/6-step endpoint schedules."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party/flux2/src"))

from lowlight_restoration.lora import inject_lora, load_lora_checkpoint  # noqa: E402
from smoke.train_foundir_blur_only_flux2_overfit_ddp import (  # noqa: E402
    encode_prompt,
    evaluate_snapshot,
    load_manifest,
    sha256,
    validate_config,
)


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_experiment(path: Path) -> dict[str, object]:
    experiment = json.loads(path.read_text())
    if experiment.get("status") != "user_authorized_no_training_rain_endpoint_schedule_diagnostic":
        raise RuntimeError("endpoint schedule diagnostic authorization changed")
    if experiment.get("inference_steps") != [1, 2, 4, 6]:
        raise RuntimeError("endpoint schedule arms changed")
    if int(experiment.get("validation_records", -1)) != 100:
        raise RuntimeError("endpoint validation cardinality changed")
    if experiment.get("protected_foundir_test_accessed") or experiment.get("sealed_internal_accessed"):
        raise RuntimeError("protected-data marker is set")
    parent_path = resolve(str(experiment["parent_config"]))
    checkpoint = resolve(str(experiment["checkpoint"]))
    if sha256(parent_path) != experiment["parent_config_sha256"]:
        raise RuntimeError("parent config identity changed")
    if sha256(checkpoint) != experiment["checkpoint_sha256"]:
        raise RuntimeError("checkpoint identity changed")
    return experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/foundir_rain_flux2_endpoint_schedule_v1.json",
    )
    args = parser.parse_args()
    config_path = args.config.resolve()
    experiment = load_experiment(config_path)
    parent_path = resolve(str(experiment["parent_config"]))
    parent = json.loads(parent_path.read_text())
    parent["_config_path"] = str(parent_path)
    validate_config(parent)
    _, validation_rows = load_manifest(parent, verify_images=False)
    if len(validation_rows) != int(experiment["validation_records"]):
        raise RuntimeError("frozen validation record count changed")

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if world != int(experiment["required_world_size"]):
        raise RuntimeError("endpoint schedule diagnostic requires exactly eight ranks")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=device)
    started = time.monotonic()
    try:
        properties = torch.cuda.get_device_properties(device)
        if not any(fragment in properties.name for fragment in experiment["allowed_gpu_name_fragments"]):
            raise RuntimeError(f"unsupported GPU: {properties.name}")
        os.environ.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TORCH_HOME=str(ROOT / parent["runtime"]["torch_home"]),
            KLEIN_4B_BASE_MODEL_PATH=str(ROOT / parent["model"]["flow_weights"]),
            AE_MODEL_PATH=str(ROOT / parent["model"]["autoencoder_weights"]),
            QWEN3_MODEL_PATH=str(ROOT / parent["model"]["text_encoder"]),
        )
        _, _, cfg_context, cfg_ids = encode_prompt(parent, device)
        from flux2.sampling import batched_prc_img
        from flux2.util import load_ae, load_flow_model
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        autoencoder = load_ae(parent["model"]["name"], device=device).eval().requires_grad_(False)
        model = load_flow_model(parent["model"]["name"], device=device).eval().requires_grad_(False)
        names = inject_lora(
            model,
            list(parent["lora"]["target_patterns"]),
            rank=int(parent["lora"]["rank"]),
            alpha=float(parent["lora"]["alpha"]),
            dropout=float(parent["lora"]["dropout"]),
        )
        if len(names) != int(parent["lora"]["expected_module_count"]):
            raise RuntimeError("FLUX LoRA target count changed")
        load_lora_checkpoint(model, resolve(str(experiment["checkpoint"])))
        metric = (
            LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)
            .to(device)
            .eval()
            .requires_grad_(False)
        )
        output_root = resolve(str(experiment["output_dir"]))
        output_root.mkdir(parents=True, exist_ok=True)
        result_path = output_root / "result.json"
        if result_path.exists():
            raise RuntimeError("endpoint schedule result already exists; refusing rerun")

        aggregates = {}
        for steps in experiment["inference_steps"]:
            arm = copy.deepcopy(parent)
            arm["inference"]["num_steps"] = int(steps)
            arm["runtime"]["output_dir"] = str(
                (output_root / f"steps_{int(steps):02d}").relative_to(ROOT)
            )
            arm_output = output_root / f"steps_{int(steps):02d}"
            aggregate = evaluate_snapshot(
                model,
                autoencoder,
                [dict(row) for row in validation_rows],
                cfg_context,
                cfg_ids,
                batched_prc_img,
                metric,
                step=int(experiment["checkpoint_step"]),
                limit=int(experiment["validation_records"]),
                config=arm,
                output_dir=arm_output,
                rank=rank,
                world=world,
                device=device,
                role="validation",
            )
            if rank == 0:
                assert aggregate is not None
                aggregates[str(steps)] = {
                    key: value for key, value in aggregate.items() if key != "rows"
                }
                print(
                    "FOUNDIR_RAIN_ENDPOINT_SCHEDULE "
                    + json.dumps({"steps": steps, **aggregates[str(steps)]}, sort_keys=True),
                    flush=True,
                )

        if rank == 0:
            gate = experiment["gate"]
            result = {
                "schema_version": 1,
                "status": "complete",
                "diagnostic_only": True,
                "model_weight_updates": False,
                "config": str(config_path.relative_to(ROOT)),
                "config_sha256": sha256(config_path),
                "parent_config_sha256": experiment["parent_config_sha256"],
                "checkpoint": experiment["checkpoint"],
                "checkpoint_sha256": experiment["checkpoint_sha256"],
                "aggregates": aggregates,
                "passing_steps": [
                    int(steps)
                    for steps, values in aggregates.items()
                    if float(values["mean_output_psnr"]) >= float(gate["minimum_psnr"])
                    and float(values["mean_output_lpips"]) <= float(gate["maximum_lpips"])
                ],
                "wall_seconds": time.monotonic() - started,
                "protected_foundir_test_accessed": False,
                "sealed_internal_accessed": False,
            }
            result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            print("FOUNDIR_RAIN_ENDPOINT_SCHEDULE_COMPLETE " + json.dumps(result, sort_keys=True), flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
