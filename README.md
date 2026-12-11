<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/tansacnet_logo_dark.png">
    <img src="docs/images/tansacnet_logo.png" alt="TanSacNet" width="480">
  </picture>
</h1>

[![Open in MATLAB Online](https://www.mathworks.com/images/responsive/global/open-in-matlab-online.svg)](https://matlab.mathworks.com/open/github/v1?repo=msiplab/TanSacNet)
[![Release](https://img.shields.io/github/v/release/msiplab/TanSacNet?include_prereleases)](https://github.com/msiplab/TanSacNet/releases)
[![Python tests](https://github.com/msiplab/TanSacNet/actions/workflows/python.yml/badge.svg)](https://github.com/msiplab/TanSacNet/actions/workflows/python.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![MATLAB R2025a+](https://img.shields.io/badge/MATLAB-R2025a%2B-orange.svg)
![Python 3.10+ / PyTorch 2.3+](https://img.shields.io/badge/Python-3.10%2B%20%7C%20PyTorch%202.3%2B-blue.svg)

**Tangent Space Adaptive Control Networks** — MATLAB and PyTorch implementations
of the **locally structured unitary network (LSUN)**.

<p align="center">
  <img src="docs/images/lsun_autoencoder.png" width="560" alt="LSUN as a self-supervised linear autoencoder: the analysis network D^T and the synthesis network D share the parameters theta">
</p>

LSUN is a lattice-structured unitary (Parseval tight) transform whose parameters
can be changed block by block. It works as a self-supervised linear autoencoder
for sampling the embedded manifold of signals, images and volumetric data as a
set of tangent space bases.

- **Unitary**: the synthesis network is the adjoint of the analysis network, so
  the input is perfectly reconstructed.
- **Locally structured**: the atoms change from location to location, unlike a
  convolutional dictionary.
- **No DC leakage** by structure, and **no nonlinear layers or iterative sparse
  solvers** at inference.
- **1-D, 2-D and 3-D** data, with the boundary operations `'Circular'` and
  `'Termination'`.
- Usable as a replacement for, or a front end to, PCA/POD, and as a linear layer
  in place of convolution layers.

The layers are custom layer classes of Deep Learning Toolbox, so they are easy
to combine into your own networks.

## Quick start

### MATLAB

```matlab
>> cd code
>> setpath      % add the package to the path
>> quickstart   % a quick tour (plain-text live script)
```

```matlab
import tansacnet.lsun.*
analyzer  = dlnetwork(fcn_createlsunlgraph2d([], 'InputSize',[32 32], ...
    'Stride',[4 4], 'OverlappingFactor',[3 3], 'Mode','Analyzer'));
synthesizer = dlnetwork(fcn_cpparamsana2syn( ...
    fcn_createlsunlgraph2d([], 'InputSize',[32 32], 'Stride',[4 4], ...
    'OverlappingFactor',[3 3], 'Mode','Synthesizer'), layerGraph(analyzer)));
x = dlarray(rand(32,32,'single'),'SSCB');
s = cell(1,2); [s{:}] = analyzer.predict(x);  % {AC, DC} coefficients
y = synthesizer.predict(s{:});                % perfect reconstruction
```

### PyTorch

```sh
pip install "torch-tansacnet @ git+https://github.com/msiplab/TanSacNet.git@v0.3.0#subdirectory=code/python"
```

```python
import torch
from torch_tansacnet import LsunAnalysis2dNetwork

analyzer = LsunAnalysis2dNetwork(input_size=[32, 32], stride=[2, 2],
                                 overlapping_factor=[3, 3], number_of_levels=0)
synthesizer = analyzer.T  # adjoint (synthesis) network
x = torch.rand(8, 1, 32, 32)  # N x C x H x W
with torch.no_grad():
    y = synthesizer(analyzer(x))  # perfect reconstruction
```

See [code/python/README.md](code/python/README.md) for details, and
[code/quickstart.ipynb](code/quickstart.ipynb) for the notebook counterpart of
`quickstart`.

<p align="center">
  <img src="docs/images/lsun_atoms.png" width="720" alt="Vorticity of a simulated flow past a cylinder with two locations A and B, and the 16 atomic images of an LSUN trained on the vorticity snapshots at each location">
  <br>
  <em>Atomic images of an LSUN trained on the vorticity snapshots of a flow
  past a cylinder (simulated by the lattice Boltzmann method) to compact the
  energy into 4 of 16 coefficients, at the near wake A and the far wake B.
  The atoms differ from location to location, unlike those of a
  convolutional dictionary.</em>
</p>

## What is in the package

| Folder | Contents |
|---|---|
| [`code/+tansacnet/+lsun`](code/+tansacnet/+lsun) | LSUN layers and the graph builders `fcn_createlsunlgraph1d/2d/3d` |
| [`code/+tansacnet/+utility`](code/+tansacnet/+utility) | Orthonormal matrix generation and GPU utilities |
| [`code/python/torch_tansacnet`](code/python/torch_tansacnet) | PyTorch layers and networks equivalent to the MATLAB ones |
| [`code/examples/lsun`](code/examples/lsun) | Training LSUN as an image approximation like PCA |
| [`code/examples/pidmd`](code/examples/pidmd), [`code/examples/tddmd`](code/examples/tddmd) | Dynamic mode decomposition with LSUN |

<details>
<summary>Folder structure</summary>

```
tansacnet
├── code
│   ├── +tansacnet
│   │   ├── +lsun         LSUN layers and graph builders
│   │   ├── +testcase     unit tests
│   │   └── +utility
│   ├── python
│   │   ├── pyproject.toml
│   │   └── torch_tansacnet
│   ├── examples
│   │   ├── lsun
│   │   ├── pidmd
│   │   └── tddmd
│   ├── mexcodes          (generated by mybuild)
│   ├── mybuild.m
│   ├── mytest.m
│   ├── quickstart.m
│   └── setpath.m
├── data
├── docs
├── resources
└── results
```

</details>

## Requirements

| | |
|---|---|
| Required | MATLAB R2025a or later (the examples are plain-text live scripts), Signal Processing Toolbox, Image Processing Toolbox, Optimization Toolbox |
| Recommended | Deep Learning Toolbox, Global Optimization Toolbox, Parallel Computing Toolbox, MATLAB Coder, GPU Coder |
| PyTorch version | Python 3.10 or later, PyTorch 2.3 or later |

## Usage

1. Change the current folder to `code` and set the path. `setpath` also works
   from any other folder.

        >> cd code
        >> setpath

2. Build the MEX codes if you have MATLAB Coder.

        >> mybuild

3. Run the unit tests to verify the installation. All test cases under
   `+tansacnet/+testcase` are executed by

        >> mytest

   A single test case can be given by its class name:

        >> mytest('tansacnet.testcase.lsun.lsunBlockDct2dLayerTestCase')

4. Example codes are in `code/examples`. Change the current folder to one of
   them and run an M-file whose name begins with `main`, such as `main_xxxx`,
   and then one that begins with `disp`, such as `disp_xxxx`.

The figures of this README are generated by
[docs/tansacnet_readme_figures.m](docs/tansacnet_readme_figures.m).

## References

* Yasas GODAGE, Eisuke KOBAYASHI, Shogo MURAMATSU, "Locally-Structured Unitary Network," APSIPA Transactions on Signal and Information Processing, https://nowpublishers.com/article/Details/SIP-2024-0008, May 2024
* Yasas GODAGE, Shogo MURAMATSU, "Tangent Space Sampling of Video Sequence with Locally Structured Unitary Network," Proc. of 2023 IEEE International Conference on Visual Communications and Image Processing (VCIP), DOI:10.1109/VCIP59821.2023.10402611, Dec. 2023

More on LSUN and related transforms: [MSIP Lab, Image Transform](https://www.eng.niigata-u.ac.jp/~msiplab/index.php/projects/imagetransform)

## Acknowledgement

This work was supported by JSPS KAKENHI Grant Numbers JP22H00512 and JP26H02490.

## Contributors

**Developers**: Yasas GODAGE (2022-2023), Eisuke KOBAYASHI (2022-2023),
Takuma KUWABARA (2024), Motoyasu SUZUKI (2024-)

**Test contributors**: Seiyu HITOMI (2024-2026), Tatsuki INOUE (2024-2025),
Mizuki TAKEFUJI (2024-2026)

## Contact

Shogo MURAMATSU, Faculty of Engineering, Niigata University,
8050 2-no-cho Ikarashi, Nishi-ku, Niigata, 950-2181, JAPAN —
https://www.eng.niigata-u.ac.jp/~msiplab/
