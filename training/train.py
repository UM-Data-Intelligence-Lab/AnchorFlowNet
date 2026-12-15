import yaml

from constants.features import ROOT, STATIC_NODES
from data.dataset import events, graph
from models.anchorflownet import AnchorFlowNet
from training.trainer import train
from utils.runtime import options


def main() -> None:
    args, config = options(training=True)
    mode = "demo" if args.demo else "smoke" if args.smoke else "full"
    output = args.output or ROOT / "results" / mode
    if output.exists():
        raise FileExistsError(f"Choose a new --output directory. {output} already exists.")
    mesh = graph(args.data_dir, args.device)
    training = events(args.data_dir, "train", first=args.smoke)
    validation = events(args.data_dir, "val", first=args.smoke)
    model = AnchorFlowNet().to(args.device)
    output.mkdir(parents=True)
    run = {**config, "mode": mode, "device": args.device, "node_columns": list(STATIC_NODES),
           "train_ids": list(training),
           "validation_ids": list(validation), "data_dir": str(args.data_dir) if args.data_dir else None}
    (output / "run.yaml").write_text(yaml.safe_dump(run), encoding="utf-8")
    train(model, mesh, training, validation, config, output, quick=args.demo or args.smoke)
    print(f"Checkpoint saved to {output / 'full.pt'}")


if __name__ == "__main__":
    main()
