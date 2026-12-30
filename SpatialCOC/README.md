# Model Description

> This is an introduction to the individual files in this folder, see the detailed description of the function in each file.

|   File Name   |                         Description                          |
| :-----------: | :----------------------------------------------------------: |
|    INR.py     | This file is used to implement the first module of SpatialCOC: Spatial Continuous Mapping (SCM) Module. This module takes the shared spatial coordinates as input and reconstructs a continuous representation of each omics. |
|   model.py    | This file is used to implement the second module of SpatialCOC: Cross-Omics Correction (COC) Module. This module focuses on capturing the nonlinear correlations among omics modalities while eliminating modality-specific noise. |
| preprocess.py | This file encompasses the preprocessing methods for spatial multi-omics data derived from various techniques. By subjecting the data to a unified preprocessing protocol, a standardized foundation is established for the subsequent performance evaluation of different methods. |
|   utils.py    | This file contains some useful functions, including the "mclust" clustering method, noise generation. |

## ✨Requirements

The Python dependencies are listed in `../requirements.txt`.