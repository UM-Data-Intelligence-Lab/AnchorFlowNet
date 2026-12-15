import torch
import torch.nn.functional as F

from constants.features import INTERVAL
from data.dataset import Graph


def full_loss(graph: Graph, step: tuple, weights: dict) -> torch.Tensor:
    dv, dq, target_v, target_q, volume, flow, rain = step
    node = F.mse_loss(dv, target_v) * weights["node_weight"]
    edge = F.mse_loss(dq, target_q) * weights["edge_scale"] * weights["edge_weight"]

    interior = ~graph.boundary
    previous = graph.volume(volume)[:, interior]
    following = graph.volume(volume + dv)[:, interior]
    rain = rain[:, interior]
    discharge = graph.flow(flow)

    # Global mass balance
    inflow = discharge[:, graph.inlet].sum(1)
    outflow = discharge[:, graph.outlet].sum(1)
    balance = (following.sum(1) - previous.sum(1)
               - inflow * INTERVAL + outflow * INTERVAL - rain.sum(1))
    global_loss = balance.abs().mean() * weights["global_scale"] * weights["global_weight"]

    # Local mass balance
    source, target = graph.index
    flux = torch.cat((discharge, -discharge), dim=1).relu()
    incoming = torch.zeros_like(volume).index_add_(1, torch.cat((target, source)), flux)
    outgoing = torch.zeros_like(volume).index_add_(1, torch.cat((source, target)), flux)
    local = (following - previous - incoming[:, interior] * INTERVAL
             + outgoing[:, interior] * INTERVAL - rain)
    local_loss = local.abs().sum(1).mean() * weights["local_scale"] * weights["local_weight"]
    return node + edge + global_loss + local_loss
