from collections import OrderedDict

import torch
from siren_pytorch import SirenNet
from torch import Tensor, nn

_WIDTH = 64
_STATIC_NODE_FEATURES = 8
_NODE_FEATURES = _STATIC_NODE_FEATURES + 3 * 2
_EDGE_FEATURES = 5 + 1 * 2


def _mlp(*widths: int) -> nn.Sequential:
    layers = []
    for i, (n_in, n_out) in enumerate(zip(widths, widths[1:])):
        layer = nn.Sequential(OrderedDict(linear=nn.Linear(n_in, n_out, bias=False)))
        if i < len(widths) - 2:
            layer.add_module("activation", nn.ReLU())
        layers.append(layer)
    return nn.Sequential(*layers)


class _DirectionalPass(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.node_mlp = _mlp(width, width, width, width)
        self.msg_mlp = _mlp(3 * width, width, width, width)

    def forward(
        self, nodes: Tensor, edges: Tensor, source: Tensor, target: Tensor
    ) -> tuple[Tensor, Tensor]:
        senders = nodes.index_select(0, source)
        receivers = nodes.index_select(0, target)
        messages = self.msg_mlp(torch.cat((receivers, edges, senders), dim=-1))
        incoming = torch.zeros_like(nodes).index_add_(0, target, messages)
        return self.node_mlp(incoming), messages


class _BidirectionalBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.conv_forward = _DirectionalPass(width)
        self.conv_backward = _DirectionalPass(width)
        self.node_fusion = _mlp(2 * width, width, width)
        self.edge_fusion = _mlp(2 * width, width, width)

    def forward(
        self, nodes: Tensor, edge_index: Tensor, edges: Tensor
    ) -> tuple[Tensor, Tensor]:
        source, target = edge_index
        fwd_nodes, fwd_edges = self.conv_forward(nodes, edges, source, target)
        rev_nodes, rev_edges = self.conv_backward(nodes, edges, target, source)
        node_delta = self.node_fusion(torch.cat((fwd_nodes, rev_nodes), dim=-1))
        edge_delta = self.edge_fusion(torch.cat((fwd_edges, rev_edges), dim=-1))
        return node_delta + nodes, edge_delta + edges


class AnchorFlowNet(nn.Module):
    """AnchorFlowNet FULL."""

    def __init__(self) -> None:
        super().__init__()
        width = _WIDTH
        static_context = _STATIC_NODE_FEATURES - 2
        self.siren_coord = SirenNet(
            dim_in=2,
            dim_hidden=width,
            dim_out=width // 2 - static_context,
            num_layers=1,
            w0_initial=30.0,
        )
        self.dynamicfeature_process = _mlp(
            _NODE_FEATURES - _STATIC_NODE_FEATURES, width, width, width // 2
        )
        self.node_encoder = _mlp(width, 2 * width, 2 * width, width)
        self.edge_encoder = _mlp(_EDGE_FEATURES, width, width, width)
        self.convs = nn.ModuleDict(
            {f"module_{i}": _BidirectionalBlock(width) for i in range(3)}
        )
        self.node_decoder = _mlp(width, 2 * width, 2 * width, 1)
        self.edge_decoder = _mlp(width, 2 * width, 2 * width, 1)

    def forward(
        self, x: Tensor, edge_index: Tensor, edge_attr: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Nodes [N, 14], edges [E, 7] -> volume and flow changes."""
        if x.ndim != 2 or x.shape[1] != _NODE_FEATURES:
            raise ValueError(f"x must have shape [N, {_NODE_FEATURES}]")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, E]")
        if edge_index.dtype != torch.long:
            raise TypeError("edge_index must use torch.long node indices")
        if edge_attr.shape != (edge_index.shape[1], _EDGE_FEATURES):
            raise ValueError(f"edge_attr must have one row per edge and {_EDGE_FEATURES} columns")

        position = self.siren_coord(x[:, :2])
        context = x[:, 2:_STATIC_NODE_FEATURES]
        history = self.dynamicfeature_process(x[:, _STATIC_NODE_FEATURES:])
        nodes = self.node_encoder(torch.cat((position, context, history), dim=-1))
        edges = self.edge_encoder(edge_attr)
        for block in self.convs.values():
            nodes, edges = block(nodes, edge_index, edges)
        return self.node_decoder(nodes), self.edge_decoder(edges)
