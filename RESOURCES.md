# Resources

This is the attribution source of truth for every third-party dataset and library the Model-Quantization project depends on. Entries are listed with their authors, licenses, and source links so the provenance of each dependency is explicit.

## Dataset

- **Caltech-101** — Li Fei-Fei, R. Fergus, and P. Perona (2004). A 101-category object-recognition image dataset used here through `torchvision.datasets.Caltech101`. The dataset is provided for **academic / research use only** and is not licensed for commercial redistribution; it should be cited as: L. Fei-Fei, R. Fergus, and P. Perona, "Learning Generative Visual Models from Few Training Examples: An Incremental Bayesian Approach Tested on 101 Object Categories," CVPR 2004. Source: <https://resolver.caltech.edu/CaltechAUTHORS:20080604-140339403> · `torchvision` loader: <https://pytorch.org/vision/stable/generated/torchvision.datasets.Caltech101.html>

## Libraries

- **PyTorch** (`torch`, `torchvision`, `torchaudio`) — PyTorch Foundation / Meta. Deep-learning framework and vision/audio utilities used for the model, training, and all quantization stages. License: BSD 3-Clause. Source: <https://pytorch.org/>

- **NumPy** — NumPy developers. Numerical array operations, used throughout evaluation and in the 4-bit packing routines. License: BSD 3-Clause. Source: <https://numpy.org/>

- **SciPy** — SciPy developers. Scientific computing stack (a transitive dependency for optimization and statistics routines). License: BSD 3-Clause. Source: <https://scipy.org/>

- **scikit-learn** — scikit-learn developers. Provides the `precision_recall_fscore_support` metrics used in evaluation. License: BSD 3-Clause. Source: <https://scikit-learn.org/>

- **Matplotlib** — Matplotlib development team. Plotting library used by `src/plotting.py` to generate the comparison figures. License: Matplotlib license (PSF-based). Source: <https://matplotlib.org/>

- **Pillow** — Jeffrey A. Clark and contributors. Image loading and processing backend for `torchvision` transforms (resize, convert to RGB). License: HPND. Source: <https://python-pillow.org/>

---

All library versions are pinned in [`requirements.txt`](requirements.txt). The Caltech-101 images are downloaded automatically by `torchvision` into the local data directory at runtime and are not redistributed with this repository.