import json
import warnings

import torch
import yaml

from constants.features import STATIC_NODES
from data.dataset import events, graph
from models.anchorflownet import AnchorFlowNet
from testing.evaluate import evaluate
from utils.runtime import options


def main() -> None:
    args, _ = options(training=False)
    record = args.model_path.with_name("run.yaml")
    run = yaml.safe_load(record.read_text(encoding="utf-8")) if record.is_file() else {}
    if "mode" in run and (run["mode"] == "demo") != args.demo:
        raise ValueError("The checkpoint and inputs must use the same demo or real mode.")
    if "node_columns" in run and tuple(run["node_columns"]) != STATIC_NODES:
        raise ValueError("Checkpoint feature order differs from the current static node columns.")
    if "node_columns" not in run and not args.demo:
        warnings.warn("Unknown checkpoint feature order. Verify it against constants/features.py.")
    model = AnchorFlowNet().to(args.device)
    state = torch.load(args.model_path, map_location=args.device, weights_only=True)
    model.load_state_dict(state, strict=True)
    mesh = graph(args.data_dir, args.device)
    for number, event in events(args.data_dir, "test", event=args.event).items():
        metrics = evaluate(model, mesh, event, args.steps)
        print(json.dumps({"event": "demo" if args.demo else number, **metrics}), flush=True)


if __name__ == "__main__":
    main()
