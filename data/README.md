# Wollombi dataset


## Download

1. Get `HDF_FILES.zip` from the [HEC-RAS dataset](https://doi.org/10.25910/9xav-0s86).
2. Use the [updated geometry](https://drive.google.com/drive/folders/1JrIhOoCzYDMZQVtuuKDYvo3wASihmpTt?usp=sharing)
   linked in the [DUALFloodGNN guide](https://github.com/acostacos/dual_flood_gnn#dataset).

## File Structure

Extract the files under the repository root.

```text
data/datasets/raw/
├── GEOMETRY/
│   ├── cell_centers_with_ele.shp
│   ├── links_with_slope.shp
│   ├── DEM.tif
│   └── ...
└── HEC-RAS Results/
    ├── Model_01.p22.hdf
    ├── ...
    └── Model_01.p77.hdf
```

## Prepare

```bash
python -m pip install -r data/requirements.txt
python -m data.prepare
```

The first run may download WhiteboxTools to derive terrain features. The
preprocessor reads the raw files and writes to a new `data/datasets/processed/`
directory. For external storage, use `--raw PATH --out NEW_PATH` and pass
`--data-dir NEW_PATH` to both training and testing.