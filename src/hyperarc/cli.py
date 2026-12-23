"""Command line interface: ``hyperarc build`` and ``hyperarc train``."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from .assembly import SCRIPT_NAME, build


def load_env_file(path, env):
    """Apply KEY=VALUE lines to ``env``. Variables already set in the shell win."""
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if not separator or not key.strip().startswith("HYPERARC_"):
            raise ValueError(f"{path}:{number}: expected HYPERARC_NAME=value")
        env.setdefault(key.strip(), value.strip())


def apply_resume(mode, env):
    """Choose which checkpoint, if any, the trainer should continue from."""
    stage2_flag, stage1_flag = "HYPERARC_RESUME_TRAINING", "HYPERARC_RESUME_PRETRAINING"
    if mode == "off":
        env[stage2_flag] = env[stage1_flag] = "0"
        return "fresh"
    if stage2_flag in env or stage1_flag in env:
        return "environment"
    run_dir = Path(env["HYPERARC_RUN_DIR"]).expanduser()

    def saved(variable, default):
        path = Path(env[variable]).expanduser() if env.get(variable) else run_dir / default
        return path.is_file() or Path(f"{path}.bak").is_file()

    if saved("HYPERARC_LATEST_PATH", "hyperarc_v1_autopilot_latest.pt"):
        env[stage2_flag] = "1"
        return "stage2"
    if saved("HYPERARC_PRETRAIN_LATEST_PATH", "hyperarc_v1_autopilot_pretrain_latest.pt"):
        env[stage1_flag] = "1"
        return "stage1"
    return "fresh"


def parser():
    root = argparse.ArgumentParser(prog="hyperarc", description="HyperArc-v1 trainer")
    commands = root.add_subparsers(dest="command", required=True)
    build_cmd = commands.add_parser("build", help="write the single-file trainer")
    build_cmd.add_argument("--output", default=SCRIPT_NAME)
    train = commands.add_parser("train", help="train (needs a CUDA or ROCm GPU)")
    train.add_argument("--config", help="env file, e.g. configs/default.env")
    train.add_argument("--data", help="training JSONL file")
    train.add_argument("--run-dir", help="folder for checkpoints and reports")
    train.add_argument("--resume", choices=("auto", "off"), default="auto")
    train.add_argument("--approve-release", action="store_true", help="operator sign-off after reviewing a report")
    train.add_argument("--gpus", type=int, default=1)
    train.add_argument("--dry-run", action="store_true", help="show the settings without training")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "build":
        print(build(Path(args.output)))
        return 0
    env = dict(os.environ)
    if args.config:
        load_env_file(args.config, env)
    if args.data:
        env["HYPERARC_DATA_PATH"] = args.data
    if args.run_dir:
        env["HYPERARC_RUN_DIR"] = args.run_dir
    env.setdefault("HYPERARC_RUN_DIR", str(Path.cwd() / "hyperarc_v1_runs"))
    if args.approve_release:
        env["HYPERARC_APPROVE_RELEASE"] = "1"
    # The export self-test runs from inside the export folder, so paths must be absolute.
    for key, value in list(env.items()):
        if key.startswith("HYPERARC_") and key.endswith(("_PATH", "_DIR")) and value:
            env[key] = str(Path(value).expanduser().resolve())
    start = apply_resume(args.resume, env)
    script = Path(env["HYPERARC_RUN_DIR"]).expanduser() / "_build" / SCRIPT_NAME
    command = [sys.executable]
    if args.gpus > 1:
        command += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={args.gpus}"]
    command.append(str(script))
    print(f"Start mode: {start}")
    if args.dry_run:
        for key in sorted(k for k in env if k.startswith("HYPERARC_")):
            print(f"{key}={'***' if 'TOKEN' in key else env[key]}")
        print("Command:", " ".join(command))
        return 0
    build(script)
    return subprocess.call(command, env=env)
