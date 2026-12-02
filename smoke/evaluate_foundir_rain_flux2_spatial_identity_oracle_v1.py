#!/usr/bin/env python3
"""GT-only feasibility oracle for spatial identity/Rain-expert merging.

This diagnostic never represents a deployable result: ground truth chooses,
independently in each patch, between the degraded input and the frozen FLUX.2
Rain output.  Its only purpose is to determine whether those two actions
contain enough complementary information to justify training a spatial MoE
gate.  It reads only the frozen source-disjoint Rain development triptychs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    ROOT
    / "checkpoints/foundir_rain_flux2_degraded_anchor_formal_v1"
    / "validation_triptychs/step_000500"
)
DEFAULT_OUTPUT = (
    ROOT
    / "checkpoints/foundir_rain_flux2_spatial_identity_oracle_v1/result.json"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def psnr(gt: torch.Tensor, prediction: torch.Tensor) -> float:
    mse = float(torch.mean((gt - prediction).square()))
    return 100.0 if mse <= 1e-12 else -10.0 * math.log10(mse)


def split_triptych(path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    if array.shape[0] <= 28 or array.shape[1] % 3:
        raise RuntimeError(f"unexpected triptych geometry: {path}: {array.shape}")
    panels = np.split(array[28:], 3, axis=1)
    tensors = tuple(
        torch.from_numpy(panel.copy()).permute(2, 0, 1).float().div(255.0)
        for panel in panels
    )
    return tensors  # type: ignore[return-value]


def patch_oracle(
    degraded: torch.Tensor,
    rain_output: torch.Tensor,
    gt: torch.Tensor,
    patch_size: int,
) -> tuple[torch.Tensor, float]:
    result = degraded.clone()
    selected = 0
    total = 0
    _, height, width = gt.shape
    for top in range(0, height, patch_size):
        for left in range(0, width, patch_size):
            ys = slice(top, min(top + patch_size, height))
            xs = slice(left, min(left + patch_size, width))
            input_error = torch.mean((degraded[:, ys, xs] - gt[:, ys, xs]).square())
            output_error = torch.mean((rain_output[:, ys, xs] - gt[:, ys, xs]).square())
            if output_error < input_error:
                result[:, ys, xs] = rain_output[:, ys, xs]
                selected += 1
            total += 1
    return result, selected / total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--patch-sizes", type=int, nargs="+", default=[8, 16, 32, 64, 128, 512])
    args = parser.parse_args()

    metrics_path = args.input_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    if metrics.get("records") != 100 or metrics.get("step") != 500:
        raise RuntimeError("oracle requires the frozen 100-record step-500 validation snapshot")
    if metrics.get("protected_foundir_test_accessed") or metrics.get("sealed_internal_accessed"):
        raise RuntimeError("protected or sealed data marker is set")

    images = sorted(args.input_dir.glob("*.png"))
    if len(images) != 100:
        raise RuntimeError(f"expected 100 triptychs, found {len(images)}")

    lpips = LearnedPerceptualImagePatchSimilarity(
        net_type="alex", normalize=True, reduction="none"
    ).eval()
    aggregates: dict[str, dict[str, float]] = {
        name: {"psnr": 0.0, "lpips": 0.0, "rain_action_fraction": 0.0}
        for name in ["input", "rain_output", *[f"patch_{value}" for value in args.patch_sizes]]
    }
    rows = []
    with torch.inference_mode():
        for path in images:
            degraded, rain_output, gt = split_triptych(path)
            candidates: dict[str, tuple[torch.Tensor, float]] = {
                "input": (degraded, 0.0),
                "rain_output": (rain_output, 1.0),
            }
            for size in args.patch_sizes:
                candidates[f"patch_{size}"] = patch_oracle(degraded, rain_output, gt, size)

            names = list(candidates)
            candidate_batch = torch.stack([candidates[name][0] for name in names])
            gt_batch = gt.unsqueeze(0).expand(len(names), -1, -1, -1)
            candidate_lpips = lpips(candidate_batch, gt_batch).reshape(-1).tolist()
            row = {"triptych": path.name, "actions": {}}
            for name, lpips_score in zip(names, candidate_lpips, strict=True):
                candidate, fraction = candidates[name]
                candidate_psnr = psnr(gt, candidate)
                aggregates[name]["psnr"] += candidate_psnr
                aggregates[name]["lpips"] += float(lpips_score)
                aggregates[name]["rain_action_fraction"] += fraction
                row["actions"][name] = {
                    "psnr": candidate_psnr,
                    "lpips": float(lpips_score),
                    "rain_action_fraction": fraction,
                }
            rows.append(row)

    for values in aggregates.values():
        for key in values:
            values[key] /= len(images)

    result = {
        "schema_version": 1,
        "status": "complete",
        "diagnostic_only": True,
        "deployable": False,
        "ground_truth_used_for_action_selection": True,
        "source": str(args.input_dir.relative_to(ROOT)),
        "source_metrics_sha256": sha256(metrics_path),
        "records": len(images),
        "patch_sizes": args.patch_sizes,
        "gate": {"minimum_psnr": 34.2, "maximum_lpips": 0.08},
        "aggregates": aggregates,
        "protected_foundir_test_accessed": False,
        "sealed_internal_accessed": False,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise RuntimeError(f"refusing to overwrite existing result: {args.output}")
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
