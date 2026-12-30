"""Compare the command lines without loading models or starting workers."""

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def test_opd_launchers_share_training_settings(tmp_path):
    root = Path(__file__).resolve().parents[2]

    def dry_run(name):
        script = root / "scripts" / f"train_{name}.sh"
        env = dict(
            os.environ, WORK=str(tmp_path), DRY_RUN="1", EXPERIMENT=name,
            STUDENT="/models/student", TEACHER="/models/teacher", ITEMS="/data/train.json", DATA_ROOT="/data",
        )
        command = subprocess.check_output(
            ["bash", str(script), "trainer.save_freq=5"], cwd=tmp_path, env=env, text=True
        )
        args = shlex.split(command)
        assert args[:4] == ["python3", "-u", "-m", "verl.trainer.main_ppo"]
        assert args[-1] == "trainer.save_freq=5"
        config = dict(value.split("=", 1) for value in args[4:])
        assert config.pop("trainer.experiment_name") == name
        assert config.pop("trainer.default_local_dir") == str(tmp_path / name / "checkpoints")
        return config

    baseline, delta = dry_run("opd"), dry_run("delta_opd")
    mode = "distillation.distillation_loss.loss_mode"
    reduction = "actor_rollout_ref.actor.loss_agg_mode"
    assert (baseline.pop(mode), baseline.pop(reduction)) == ("reverse_kl_topk", "token-mean")
    assert (delta.pop(mode), delta.pop(reduction)) == ("delta_opd", "token-mean")
    assert baseline == delta
    assert baseline["distillation.distillation_loss.topk"] == "64"
    assert not list(tmp_path.iterdir())


def test_stale_prompt_cache_fails_before_loading_models(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("_train.sh", "_env.sh", "train_delta_opd.sh"):
        shutil.copy(Path(__file__).resolve().parents[2] / "scripts" / name, scripts)
    cache = tmp_path / "prompts_online.parquet"
    pq.write_table(pa.table({"agent_name": ["old_agent"], "opd_tools": ["[]"]}), cache)
    env = dict(
        PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        WORK=str(tmp_path), STUDENT="student", TEACHER="teacher", ITEMS="items.json", DATA_ROOT=".",
        PYTHONPATH=os.environ.get("PYTHONPATH", ""),
    )
    result = subprocess.run(
        ["bash", str(scripts / "train_delta_opd.sh")], env=env, cwd=tmp_path, text=True, capture_output=True,
    )
    assert result.returncode != 0
    assert "incompatible prompts" in result.stderr
    assert pq.read_schema(cache).names == ["agent_name", "opd_tools"]
