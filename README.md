# IDEA

The code of paper _**IDEA: Cross-modal Partial Information Decomposition for Multi-modal Entity Alignment**_.


## Datasets
- **Cross-KG datasets**: The original cross-KG datasets (FB15K-DB15K/YAGO15K) comes from [MMKB](https://github.com/mniepert/mmkb).
- **Bilingual datasets**: The multi-modal version of DBP15K dataset comes from the [EVA](https://github.com/cambridgeltl/eva).

## Train
- **How to run**: Using script file
```
bash run.sh
```
## Environment

Create the conda environment from the provided file:

```bash
conda env create -f env.yml
conda activate LoginMEA
```

The environment file specifies Python 3.6, PyTorch 1.10.2 with CUDA 11.3, and
the Python packages used by the experiments. The model imports
`torch_scatter` in `src/models.py`; if it is not available in your local
environment, install a version that matches your PyTorch and CUDA versions.

## Repository Structure

```text
PIDMEA/
|-- env.yml                  # Conda environment specification.
|-- run_mmkb.sh              # Example shell script for MMKB-style experiments.
|-- README.md                # This reproducibility guide.
|-- files/                   # Auxiliary files used by the repository.
|-- logs/                    # Example experiment logs.
|-- src/
|   |-- run.py               # Main entry point: arguments, data init, training, testing.
|   |-- Load.py              # Feature loaders for triples, attributes, relations, images and names.
|   |-- models.py            # Main encoders: RRGAT, MultiModalEncoderMrFusion, StructureCompensator.
|   |-- InteractionMoE.py    # Interaction mixture-of-experts and interaction losses.
|   |-- Mfusion.py           # Transformer-style multi-modal fusion blocks.
|   |-- loss.py              # Alignment and multi-loss modules.
|   |-- utils.py             # Sparse utilities, distance computation, CSLS and ranking metrics.
|   |-- __init__.py
```
