"""Offline checks for credentials, launcher defaults."""

import asyncio
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


class ReleaseConfigTests(unittest.TestCase):
    def test_executor_does_not_forward_parent_environment(self):
        # Import the child entry point directly, without initializing web clients.
        with patch.object(sys, "path", [str(HERE / "tools"), *sys.path]):
            import code_executor as executor

        parent = {
            "JUDGE_API_KEY": "unused",
            "DASHSCOPE_API_KEY": "unused",
            "SERPER_API_KEY": "unused",
            "FIRECRAWL_API_KEY": "unused",
            "OMNIGAIA_JUDGE_API_KEY": "unused",
            "OMNIGAIA_ASR_API_KEY": "unused",
            "WANDB_API_KEY": "unused",
            "PYTHONPATH": "/example",
            "CUSTOM_SETTING": "private",
            "OMP_NUM_THREADS": "2",
        }
        with patch.dict(os.environ, parent, clear=True):
            with patch.object(executor.subprocess, "Popen", side_effect=OSError("test")) as start:
                asyncio.run(executor.code_executor("print(2 + 2)"))
        start.assert_called_once()
        options = start.call_args.kwargs
        child = options["env"]
        self.assertEqual(set(child).intersection(parent), {"OMP_NUM_THREADS"})
        self.assertEqual(child["HOME"], options["cwd"])
        self.assertFalse(Path(options["cwd"]).exists())

    def test_launcher_uses_a_placeholder_instead_of_cloud_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "items.json").write_text('[{"id": 1}]', encoding="utf-8")
            env = dict(
                os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
                DRY_RUN="1", MODEL=".", DATA_ROOT=".", ITEMS="items.json", OUT="out",
                OMNIGAIA_AGENT_API_KEY="unused", JUDGE_API_KEY="unused", RUNS="4",
            )
            for benchmark in ("omnigaia", "visualsimpleqa", "videodr"):
                script = REPO / "scripts" / f"eval_{benchmark}.sh"
                args = shlex.split(subprocess.check_output(["bash", str(script)], env=env, cwd=root, text=True))
                self.assertNotIn("unused", args)
                self.assertEqual(args[args.index("--api_key") + 1], "EMPTY")
                self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
                self.assertEqual(args[args.index("--runs") + 1], "4")
                self.assertEqual(args[args.index("--expected") + 1], "1")
                self.assertEqual(Path(args[args.index("--input_file") + 1]), root / "items.json")
            self.assertFalse((root / "out").exists())

    def test_legacy_asr_and_judge_keys_stay_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            env = {"PATH": os.defpath, "REPO": directory, "OMNIGAIA_JUDGE_API_KEY": "judge"}
            script = str(REPO / "scripts/_env.sh")
            for key in ("", "asr"):
                env["OMNIGAIA_ASR_API_KEY"] = key
                subprocess.run(
                    ["bash", "-euc", 'source "$1"; test "$JUDGE_API_KEY" = judge; test "$DASHSCOPE_API_KEY" = "$2"',
                     "test", script, key],
                    env=env, check=True,
                )


if __name__ == "__main__":
    unittest.main()
