# AnchorFlowNet

AnchorFlowNet is a graph neural network for flood modeling. It predicts how
water volume changes in each mesh cell and how flow changes between cells
over the next time step.

## Quick Start

From the repository root, use Python 3.12 in a fresh environment.

```bash
python -m pip install -r requirements.txt
python train.py --demo
python test.py --demo --model_path results/demo/full.pt
```

The CPU demo generates a tiny graph in memory and runs one update at each
horizon (2, 4 and 6 steps). Its scores only check that the code runs.

## Train and Test

Follow the [dataset instructions](data/README.md) first.

```bash
python train.py --config configs/full.yaml
python test.py --model_path results/full/full.pt
```

Training saves a checkpoint and validation history. Use a new `--output`
directory for another run. Testing reports volume and flow RMSE per event.
The model uses prescribed boundary values and forcing throughout the rollout.

## Acknowledgments

AnchorFlowNet builds on [DUALFloodGNN](https://github.com/acostacos/dual_flood_gnn)
and uses [siren-pytorch](https://github.com/lucidrains/siren-pytorch) to encode coordinates.
