# distpinns

This repo contains Python implementation of distributed physics-informed neural networks for reconstructing incompressible velocity and pressure fields from sparse velocity measurements. It partitions the space–time domain, trains a local network on each rank, and exchanges predictions in overlapping ghost layers. A pressure anchor aligns the pressure predictions across subdomains.

The [`examples/`](examples/) directory contains training scripts for a 2D lid-driven cavity, a 2D cylinder wake, and a 3D cylinder wake.

## Environment setup

The package requires Python 3.10 or later, PyTorch, and PyTorch Lightning. From the repository root, create the Conda environment and install the packages.

```bash
conda env create -f environment.yml
conda activate pinns
python -m pip install -e .
```

## License

distpinns is released under the [MIT License](LICENSE).
