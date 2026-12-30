#!/usr/bin/env python
"""
File: __init__.py
Description:
    SpatialCOC package for spatial multi-omics
    integration and spatial domain identification.

Copyright (C) 2026 XJTU-Yelab
License: GNU GPLv3
Version: 2.0.0
Created on: 2026-03-25
Last modified: 2026-12-28
Author(s):
    - Mingxuan Li (3123154029@stu.xjtu.edu.cn)
"""

__author__ = "Mingxuan Li"
__email__ = "3123154029@stu.xjtu.edu.cn"
__version__ = "2.0.0"

# Import main classes and functions
from .preprocess import preprocessing
from .utils import (
    mclust_R,
    calculate_chaos,
    metrics_clustering,
    fix_seed,
    reorder_categories
)
from .INR import SCM
from .model import COC

__all__ = [
    ## Preprocessing
    "preprocessing",
    ## Utils
    "mclust_R",
    "calculate_chaos",
    "metrics_clustering",
    "fix_seed",
    "reorder_categories",
    ## Model
    "SCM",
    "COC"
]
