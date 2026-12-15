# AnchorFlowNet

AnchorFlowNet is a graph neural network for flood modeling. It predicts how
water volume changes in each mesh cell and how flow changes between cells
over the next time step.

This preview includes the FULL model and a CPU example with synthetic data
and random weights. Training scripts and pretrained weights are not included.

## Quick Start

With Python 3.10 or later, run these commands from the repository root.

```bash
python -m pip install -e .
python -m anchorflownet
```

The example prints the output shapes for four cells and three shared faces.

```text
Volume changes (4, 1)
Flow changes   (3, 1)
```

Run the tests with `python -m unittest discover -s test/unit -v`.

## Acknowledgments

AnchorFlowNet builds on [DUALFloodGNN](https://github.com/acostacos/dual_flood_gnn)
and uses [siren-pytorch](https://github.com/lucidrains/siren-pytorch) to encode coordinates.
