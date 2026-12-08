# Setup

[Back to the overview](../README.md)

## Environment

Python 3.12 and a CUDA GPU. Everything installs into a virtual environment
inside the repository.

```bash
python -m venv .venv
source .venv/bin/activate
```

## The stitching library

Graph surgery comes from a fork of `nn-library`, installed from a local clone
under `external/`:

```bash
git clone -b dev-graph-surgery-fixes https://github.com/mkds622/nn-library external/nn-library
```

## Dependencies

`requirements.txt` pins every package, and installs the clone above in
editable mode:

```bash
pip install -r requirements.txt
```

## Data

The runs use ImageNet-100, built as a tree of symbolic links into a full
ImageNet installation:

```bash
python scripts/makeImageNet100/make_imagenet100.py \
    --source /data/datasets/imagenet \
    --dest data/imagenet-100 \
    --classes scripts/makeImageNet100/imagenet100_classes.txt
```

The source needs `train/<class>/` and `val/<class>/` directories. In each
config, `dataset.root` points at the ImageNet-100 tree and
`dataset.label_reference` at the full ImageNet training split, whose class
order the models use.

## Models

Both backbones load from `timm` on first use:

| Label | Model |
|---|---|
| A | `vit_base_patch16_224.augreg_in21k_ft_in1k` |
| B | `deit_base_patch16_224.fb_in1k` |

## Check the installation

```bash
python -m pytest tests -q
python scripts/run.py --config configs/case1_smoke.yaml --dry-run
```