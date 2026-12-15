import torch

from data.dataset import Event, Graph


def rollout(model, graph: Graph, values: Event, steps: int):
    nodes, edges, rain = values
    batch, _, n, _ = nodes.shape
    index = graph.index
    offsets = torch.arange(batch, device=index.device).view(-1, 1, 1) * n
    index = (index + offsets).transpose(0, 1).reshape(2, -1)
    static_x = graph.nodes.expand(batch, -1, -1)
    static_e = graph.edges.expand(batch, -1, -1)
    volume = nodes[:, :2, :, 2].transpose(1, 2)
    flow = edges[:, :2].transpose(1, 2)
    for i in range(1, steps + 1):
        forcing = nodes[:, i-1:i+1, :, :2].permute(0, 2, 3, 1).flatten(2)
        x = torch.cat((static_x, forcing, volume), dim=-1)
        attr = torch.cat((static_e, flow), dim=-1)
        dv, dq = model(x.flatten(0, 1), index, attr.flatten(0, 1))
        current_v, current_q = volume[..., 1], flow[..., 1]
        target_v = nodes[:, i+1, :, 2] - nodes[:, i, :, 2]
        target_q = edges[:, i+1] - edges[:, i]
        # Boundary conditions
        dv = torch.where(graph.boundary, target_v, dv.reshape_as(current_v))
        dq = torch.where(graph.inlet | graph.outlet, target_q, dq.reshape_as(current_q))
        volume = torch.stack((current_v, current_v + dv), dim=-1)
        flow = torch.stack((current_q, current_q + dq), dim=-1)
        yield dv, dq, target_v, target_q, current_v, current_q, rain[:, i]
