import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.dataset import Event, Graph
from loss.full import full_loss
from testing.evaluate import evaluate
from utils.rollout import rollout


class Windows:
    def __init__(self, data: dict[int, Event], horizon: int):
        self.length = horizon + 2
        self.samples = [(event, start) for event in data.values()
                        for start in range(len(event.nodes) - self.length + 1)]
        if not self.samples:
            raise ValueError("No complete training windows")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int) -> Event:
        event, start = self.samples[index]
        return Event(*(a[start:start + self.length] for a in event))


def train(model, graph: Graph, training: dict, validation: dict, config: dict,
          directory: Path, quick: bool) -> None:
    cfg = config["training"]
    horizons = cfg["horizons"]
    data = Windows(training, max(horizons))
    batches = DataLoader(data, batch_size=1 if quick else cfg["batch_size"], shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=cfg["lr_decay"])
    checkpoint = directory / "full.pt"
    for stage, horizon in enumerate(horizons):
        if stage:
            scheduler.step()
        best = (float("inf"), float("inf"))
        patience = 0
        for epoch in range(1, (1 if quick else cfg["epochs_per_stage"]) + 1):
            model.train()
            total = 0.0
            for count, batch in enumerate(batches, 1):
                optimizer.zero_grad(set_to_none=True)
                values = Event(*(a.to(graph.nodes.device) for a in batch))
                steps = rollout(model, graph, values, horizon)
                loss = torch.stack([full_loss(graph, step, config["loss"]) for step in steps]).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Training loss is not finite")
                loss.backward()
                torch.nn.utils.clip_grad_value_(model.parameters(), cfg["clip_value"])
                optimizer.step()
                total += loss.item()
                if quick:
                    break

            scores = [evaluate(model, graph, e, horizon if quick else None)
                      for e in validation.values()]
            pair = tuple(sum(s[k] for s in scores) / len(scores)
                         for k in ("volume_rmse", "flow_rmse"))
            improved = all(a < b for a, b in zip(pair, best))
            record = {"horizon": horizon, "epoch": epoch, "updates": count,
                      "loss": total / count, "val_volume_rmse": pair[0],
                      "val_flow_rmse": pair[1], "saved": improved}
            print(json.dumps(record), flush=True)
            with (directory / "history.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(record) + "\n")
            if improved:
                best = pair
                patience = 0
                torch.save(model.state_dict(), checkpoint)
            else:
                patience += 1
                if patience >= cfg["patience"]:
                    break
        model.load_state_dict(torch.load(checkpoint, map_location=graph.nodes.device,
                                         weights_only=True), strict=True)
