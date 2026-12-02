import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
QUALIFICATION = ROOT / "configs/foundir_rain_flux2_direct_endpoint_distillation_qualification_v1.json"
FORMAL = ROOT / "configs/foundir_rain_flux2_direct_endpoint_distillation_formal_v1.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def test_direct_endpoint_configs_freeze_the_actual_fix() -> None:
    qualification = json.loads(QUALIFICATION.read_text())
    formal = json.loads(FORMAL.read_text())
    for config in (qualification, formal):
        assert config["status"] == "user_authorized_rain_flux2_direct_endpoint_distillation"
        assert config["data"]["train_records"] == 38334
        assert config["data"]["train_source_groups"] == 5780
        assert config["data"]["sampling"] == "uniform_source_group_then_uniform_record"
        assert config["training"]["objective"] == "direct_endpoint_rgb_teacher_distillation"
        assert config["training"]["timestep"] == 1.0
        assert config["training"]["anchor_noise_scale"] == 0.0
        assert config["training"]["gradient_accumulation_steps_by_world_size"] == {"4": 8, "8": 4}
        assert config["distributed"]["allowed_world_sizes"] == [4, 8]
        assert config["training"]["losses"]["lpips_weight"] > 0
        assert config["training"]["losses"]["teacher_l1_weight"] > 0
        assert config["inference"]["num_steps"] == 1
        assert config["gate"]["automatic_formal_launch"] is False
        for section, path_key, hash_key in (
            ("data", "manifest", "manifest_sha256"),
            ("data", "metadata", "metadata_sha256"),
            ("initialization", "parent_lora", "parent_lora_sha256"),
            ("teacher", "adapted_checkpoint", "adapted_checkpoint_sha256"),
        ):
            path = ROOT / config[section][path_key]
            assert path.is_file()
            assert sha256(path) == config[section][hash_key]
    assert qualification["training"]["max_steps"] == 25
    assert qualification["gate"]["qualification_only"] is True
    assert formal["training"]["max_steps"] == 3000
    assert formal["gate"]["qualification_only"] is False
    assert qualification["runtime"]["output_dir"] != formal["runtime"]["output_dir"]


def test_launcher_does_not_chain_formal_after_qualification() -> None:
    launcher = (ROOT / "smoke/run_foundir_rain_flux2_direct_endpoint_distillation_v1_8gpu.sh").read_text()
    assert "RAIN_DIRECT_ENDPOINT_MODE" in launcher
    assert '--nproc_per_node="$GPU_COUNT"' in launcher
    assert "automatic" not in launcher.lower()
    assert "RAIN_DIRECT_ENDPOINT_MODE=formal" not in launcher


def test_trainer_uses_final_rgb_and_frozen_teacher_every_step() -> None:
    trainer = (ROOT / "smoke/train_foundir_rain_flux2_direct_endpoint_distillation_v1_ddp.py").read_text()
    assert "teacher_output_01 = teacher" in trainer
    assert "predicted_clean = degraded - unpack_tokens" in trainer
    assert "rgb_mse =" in trainer
    assert "perceptual = metric" in trainer
    assert "spatial_highpass(decoded)" in trainer
    assert "source_group" in trainer
    assert "official_foundir_test_accessed\": False" in trainer
