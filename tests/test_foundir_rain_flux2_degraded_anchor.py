from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from smoke.train_foundir_blur_only_flux2_overfit_ddp import (
    load_manifest,
    materialize_record,
    restore,
    validate_config,
)


ROOT = Path(__file__).resolve().parents[1]
QUALIFICATION = ROOT / "configs/foundir_rain_flux2_degraded_anchor_qualification_v1.json"
FORMAL = ROOT / "configs/foundir_rain_flux2_degraded_anchor_formal_v1.json"


def load(path: Path) -> dict:
    config = json.loads(path.read_text())
    config["_config_path"] = str(path)
    return config


@pytest.mark.parametrize(
    "path,max_steps,checkpoints,qualification_only",
    [
        (QUALIFICATION, 25, [25], True),
        (FORMAL, 5000, [500, 1000, 2000, 3500, 5000], False),
    ],
)
def test_frozen_phase_contract(path, max_steps, checkpoints, qualification_only) -> None:
    config = load(path)
    validate_config(config)
    assert config["training"]["max_steps"] == max_steps
    assert config["training"]["checkpoint_steps"] == checkpoints
    assert config["gate"]["qualification_only"] is qualification_only
    assert config["data"]["loading"] == "per_rank_lazy_crop_cache"
    assert config["lora"]["initialization"] == "fresh_zero_lora"
    assert config["gate"]["validation_psnr_minimum"] == 34.2
    assert config["gate"]["validation_lpips_maximum"] == 0.08


def test_qualification_cannot_be_mutated_into_formal() -> None:
    config = load(QUALIFICATION)
    config["training"]["max_steps"] = 5000
    config["training"]["checkpoint_steps"] = [500, 1000, 2000, 3500, 5000]
    with pytest.raises(RuntimeError, match="Rain degraded-anchor fidelity contract changed"):
        validate_config(config)


def test_frozen_manifest_is_source_disjoint_and_exactly_100_validation_records() -> None:
    train, validation = load_manifest(load(QUALIFICATION), verify_images=False)
    assert len(train) == 1580
    assert len(validation) == 100
    assert len({row["source_group"] for row in validation}) == 100
    assert not ({row["source_group"] for row in train} & {row["source_group"] for row in validation})
    assert all(row["split"] == "validation" for row in validation)
    assert all(row["category"] == "10Rain" for row in train + validation)


def test_rain_record_is_loaded_only_when_materialized(monkeypatch) -> None:
    import smoke.train_foundir_blur_only_flux2_overfit_ddp as trainer

    calls = []
    monkeypatch.setattr(
        trainer, "load_crop",
        lambda row, crop_size: (calls.append((row["record_id"], crop_size)) or (torch.zeros(3, 2, 2), torch.ones(3, 2, 2))),
    )
    record = {"record_id": "rain-lazy"}
    assert "lq" not in record
    assert materialize_record(record, 512) is record
    assert materialize_record(record, 512) is record
    assert calls == [("rain-lazy", 512)]


def test_anchored_restore_uses_only_conditional_context(monkeypatch) -> None:
    import flux2.sampling as sampling

    monkeypatch.setattr(sampling, "scatter_ids", lambda value, _ids: [value])

    class Autoencoder:
        @staticmethod
        def encode(value):
            return value

        @staticmethod
        def decode(value):
            return value

    seen = {}

    class Model:
        def __call__(self, *, x, x_ids, timesteps, ctx, ctx_ids, guidance):
            seen["ctx"] = ctx.detach().clone()
            seen["ctx_ids"] = ctx_ids.detach().clone()
            return torch.zeros_like(x)

    def pack(value):
        batch, channels, height, width = value.shape
        tokens = value.reshape(batch, channels, height * width).transpose(1, 2)
        ids = torch.zeros(batch, height * width, 3, dtype=value.dtype)
        return tokens, ids

    lq = torch.zeros(1, 3, 2, 2)
    cfg_context = torch.stack([torch.zeros(2, 4), torch.ones(2, 4)])
    cfg_ids = torch.stack([torch.zeros(2, 3), torch.ones(2, 3)])
    output = restore(
        Model(), Autoencoder(), lq, cfg_context, cfg_ids, pack,
        seed=1, steps=1, reference_time=10, anchor_noise_scale=0.05,
    )
    assert output.shape == lq.shape
    assert torch.equal(seen["ctx"], cfg_context[-1:])
    assert torch.equal(seen["ctx_ids"], cfg_ids[-1:])


def test_launcher_never_resumes_or_chains_formal() -> None:
    launcher = (ROOT / "smoke/run_foundir_rain_flux2_degraded_anchor_v1_8gpu.sh").read_text()
    assert "--resume" not in launcher
    assert "automatic_full_development_launch" not in launcher
    assert "--nproc_per_node=8" in launcher
