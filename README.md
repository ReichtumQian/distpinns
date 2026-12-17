# distpinns

This repo contains Python implementation of distributed physics-informed neural networks for reconstructing incompressible velocity and pressure fields from sparse velocity measurements. It partitions the space–time domain, trains a local network on each rank, and exchanges predictions in overlapping ghost layers. A pressure anchor aligns the pressure predictions across subdomains.

The [`examples/`](examples/) directory contains training scripts for a 2D lid-driven cavity, a 2D cylinder wake, and a 3D cylinder wake.

## Datasets

Download the 2D lid-driven cavity and cylinder wake reference datasets from [Hugging Face](https://huggingface.co/datasets/reichtum/distpinns/tree/main). Place the files at these paths relative to the repository root.

| Hugging Face file | Local path |
| --- | --- |
| `cavity2D/cavity_Re100.mat` | `examples/cavity_flow/data/cavity_Re100.mat` |
| `cylinder2D/cylinder2D_Re100_ref.mat` | `examples/cylinder_2D/data/cylinder2D_Re100_ref.mat` |

## Environment setup

The package requires Python 3.10 or later, PyTorch, and PyTorch Lightning. From the repository root, create the Conda environment and install the packages.

```bash
conda env create -f environment.yml
conda activate pinns
python -m pip install -e .
```

## License

Code is released under the [MIT License](LICENSE).

[`distpinns/models/gradient_fn.py`](distpinns/models/gradient_fn.py) is adapted from [PINNs-Torch](https://github.com/rezaakb/pinns-torch/blob/3326ea2a12e8c382b9f25e040f5c9cede3127034/pinnstorch/utils/gradient_fn.py) and is distributed under the [BSD 3-Clause License](LICENSE.pinns-torch).
