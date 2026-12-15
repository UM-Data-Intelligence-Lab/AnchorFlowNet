import hashlib
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import yaml
from torch import Tensor

from constants.features import EPS, STATIC_EDGES, STATIC_NODES, event_files


class Graph(NamedTuple):
    nodes: Tensor
    edges: Tensor
    index: Tensor
    boundary: Tensor
    inlet: Tensor
    outlet: Tensor
    volume_mean: float
    volume_std: float
    flow_mean: float
    flow_std: float

    def volume(self, value: Tensor) -> Tensor:
        return (value * self.volume_std + self.volume_mean).relu()

    def flow(self, value: Tensor) -> Tensor:
        return value * self.flow_std + self.flow_mean


class Event(NamedTuple):
    nodes: Tensor  # [time, node, feature]
    edges: Tensor  # [time, face]
    rainfall: Tensor  # [time, node], m³


def graph(root: Path | None, device: str) -> Graph:
    if root is None:
        rng = torch.Generator().manual_seed(7)
        nodes = torch.randn(5, 8, generator=rng)
        edges = torch.randn(5, 5, generator=rng)
        index = torch.tensor([[3, 0, 1, 0, 2], [0, 1, 2, 2, 4]])
        boundary = torch.arange(5) >= 3
        inlet, outlet = index[0] == 3, index[1] == 4
        stats = (10.0, 1.0, 0.0, 1.0)
    else:
        if not (root / "features_stats.yaml").is_file():
            raise FileNotFoundError(f"Missing FULL data at {root}. Run python -m data.prepare first.")
        with np.load(root / "constant_values.npz", allow_pickle=False) as archive:
            index = archive["edge_index"]
            digest = hashlib.sha256(index.astype("<i8").tobytes()).hexdigest()
            if digest != "cb6eb27af52afa750c93e50a858f7fddb907728894080bd7d891f8a49b53e5f7":
                raise ValueError("Unexpected FULL face order or direction. Rebuild with data.prepare.")
            if (tuple(archive.get("node_columns", ())) != STATIC_NODES
                    or tuple(archive.get("edge_columns", ())) != STATIC_EDGES):
                raise ValueError("Missing or incompatible feature order. Rebuild with data.prepare.")
            nodes, edges = archive["static_nodes"], archive["static_edges"]
        with np.load(root / "boundary_condition_masks.npz", allow_pickle=False) as masks:
            boundary = masks["boundary_nodes_mask"]
            inlet, outlet = masks["inflow_edges_mask"], masks["outflow_edges_mask"]
            if not np.array_equal(inlet | outlet, masks["boundary_edges_mask"]):
                raise ValueError("Inconsistent boundary masks")
        metadata = yaml.safe_load((root / "features_stats.yaml").read_text(encoding="utf-8"))
        volume, flow = metadata["water_volume"], metadata["face_flow"]
        stats = (volume["mean"], volume["std"] + EPS, flow["mean"], flow["std"] + EPS)
    arrays = (nodes, edges, index, boundary, inlet, outlet)
    return Graph(*(torch.as_tensor(a, device=device) for a in arrays), *stats)


def events(root: Path | None, split: str, *, first=False, event=None) -> dict[int, Event]:
    selected = event_files()[split]
    if event is not None:
        if event not in selected:
            raise ValueError(f"Event {event} is outside the {split} split")
        selected = {event: selected[event]}
    if root is None:
        number = {"train": -1, "val": -2, "test": -3}[split]
        rng = torch.Generator().manual_seed(-number)
        x = torch.rand(10, 5, 3, generator=rng)
        x[:, 3:] = 0
        q = torch.randn(10, 5, generator=rng) * 0.01
        return {number: Event(x, q, x[:, :, 1])}

    result = {}
    for number in selected:
        path = root / f"dynamic_values_event_{number}.npz"
        with np.load(path, allow_pickle=False) as archive:
            x, q = archive["dynamic_nodes"], archive["dynamic_edges"]
            rain = archive["node_rainfall_per_ts"]
            if (x.shape != (576, 1129, 3) or q.shape != (576, 2473, 1)
                    or rain.shape != x.shape[:2]):
                raise ValueError(f"Unexpected event dimensions in {path}")
            result[number] = Event(*(torch.from_numpy(a) for a in (x, q[..., 0], rain)))
        if first:
            break
    return result
