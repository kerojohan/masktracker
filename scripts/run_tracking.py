from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VIDEO_PATH = ROOT / "clip.mp4"
OUTPUT_DIR = ROOT / "outputs"


def build_command(args: argparse.Namespace) -> list[str]:
    output_video = OUTPUT_DIR / "clip.tracked.mp4"
    output_mot = OUTPUT_DIR / "clip.mot.txt"

    command = [
        "trackers",
        "track",
        "--source",
        str(VIDEO_PATH),
        "--output",
        str(output_video),
        "--mot-output",
        str(output_mot),
        "--model",
        args.model,
        "--tracker",
        args.tracker,
        "--model.confidence",
        str(args.confidence),
        "--overwrite",
        "--show-labels",
        "--show-trajectories",
    ]

    if args.device:
        command.extend(["--model.device", args.device])
    if args.display:
        command.append("--display")

    return command


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Roboflow trackers on the local clip.mp4 file.")
    parser.add_argument("--model", default="rfdetr-nano", help="Detection model to use.")
    parser.add_argument("--tracker", default="bytetrack", help="Tracker implementation to use.")
    parser.add_argument("--confidence", type=float, default=0.5, help="Detection confidence threshold.")
    parser.add_argument("--device", default="auto", help="Device to run inference on: auto, cpu, cuda, mps.")
    parser.add_argument("--display", action="store_true", help="Show a live preview window while processing.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    command = build_command(args)
    env = os.environ.copy()
    env["PATH"] = f"{ROOT / '.venv' / 'bin'}:{env.get('PATH', '')}"
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
