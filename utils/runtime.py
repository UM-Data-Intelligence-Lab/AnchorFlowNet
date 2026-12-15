import argparse
from pathlib import Path

import torch
import yaml

from constants.features import ROOT


def options(training: bool):
    parser = argparse.ArgumentParser(description="AnchorFlowNet FULL")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/full.yaml")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    datasets = parser.add_mutually_exclusive_group()
    datasets.add_argument("--data-dir", type=Path, help="Prepared FULL data directory")
    datasets.add_argument("--demo", action="store_true", help="Use synthetic inputs in memory")
    if training:
        parser.add_argument("--output", type=Path, help="New training output directory")
        parser.add_argument("--smoke", action="store_true", help="One real update per stage")
    else:
        parser.add_argument("--model_path", type=Path, required=True)
        parser.add_argument("--event", type=int, help="One held-out event ID")
        parser.add_argument("--steps", type=int, help="Rollout length, default to the entire event")
    args = parser.parse_args()
    if args.demo and (getattr(args, "smoke", False) or getattr(args, "event", None) is not None):
        parser.error("--demo cannot be combined with real-event options")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.demo:
        args.device = "cpu"
    else:
        args.data_dir = args.data_dir or ROOT / config["data_dir"]
    torch.manual_seed(config["seed"])
    return args, config
