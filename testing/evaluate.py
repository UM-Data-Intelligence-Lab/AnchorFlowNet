import torch

from data.dataset import Event, Graph
from utils.rollout import rollout


@torch.inference_mode()
def evaluate(model, graph: Graph, event: Event, steps: int | None = None) -> dict:
    model.eval()
    available = len(event.nodes) - 2
    steps = available if steps is None else steps
    if not 1 <= steps <= available:
        raise ValueError(f"Use between 1 and {available} rollout steps.")
    batch = Event(*(v[:steps+2].unsqueeze(0).to(graph.index.device) for v in event))
    errors = []
    for t, (dv, dq, tv, tq, v, q, _) in enumerate(rollout(model, graph, batch, steps), 1):
        volume = graph.volume(v + dv) - graph.volume(batch.nodes[:, t, :, 2] + tv)
        flow = graph.flow(q + dq) - graph.flow(batch.edges[:, t] + tq)
        errors.append(torch.stack((volume[:, ~graph.boundary].square().mean(), flow.square().mean())))
    rmse = torch.stack(errors).sqrt().mean(0)
    if not torch.isfinite(rmse).all():
        raise FloatingPointError("Non-finite rollout. Check the model and normalization statistics.")
    return {"steps": steps, "volume_rmse": rmse[0].item(), "flow_rmse": rmse[1].item()}
