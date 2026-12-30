# SpatialCOC: Results Reproduction and Visualization

> Use the notebooks in Reproduction to explore the results reported in the SpatialCOC paper and regenerate individual plots from saved results. You can use the saved clustering labels without retraining SpatialCOC or the comparison methods.

## ✔️Data Access

All result files are available on Zenodo. Please download and extract them into the `./Results/` subdirectory, placing each h5ad file directly in that directory.

> 🔗 https://doi.org/10.5281/zenodo.20115541

Some visualization scripts also require the original input datasets.
Please download them from Zenodo and extract them into the `./Data/` directory.

> 🔗 https://doi.org/10.5281/zenodo.17655345

## Additional Dependencies

Some reproduction notebooks require additional Python packages for spatial autocorrelation analysis and Excel file processing.

```bash
pip install squidpy openpyxl
```

## 📈.h5ad Files

All results from benchmark methods and SpatialCOC are provided. The `.h5ad` file, a storage format for AnnData objects, is used to store the following core results:

|         Field          |    Type     |                Description                 |
| :--------------------: | :---------: | :----------------------------------------: |
| anndata.obs['method']  | categorical | Clustering assignments per method/modality |
| anndata.obsm['method'] |   ndarray   |   Low-dimensional integrative embeddings   |


## 🖼️Reproduction Folder

The `Reproduction/` directory contains executable scripts for reproducing main figures from the SpatialCOC publication.

## 🚀Benchmarking

Seven methods for comparison with SpatialCOC. Apply the same preprocessing procedure, and then run each method’s program following its official guidelines.

|   Method    |        Category         |                          Reference                           |
| :---------: | :---------------------: | :----------------------------------------------------------: |
| SpatialGlue |   Spatial multi-omics   | [Source](https://www.nature.com/articles/s41592-024-02316-4) |
|   COSMOS    |   Spatial multi-omics   | [Source](https://www.nature.com/articles/s41467-024-55204-y) |
| Seurat WNN  | single-cell multi-omics | [Source](https://www.cell.com/cell/fulltext/S0092-8674(21)00583-3) |
|   MultiVI   | single-cell multi-omics | [Source](https://www.nature.com/articles/s41592-023-01909-9) |
|  MultiMAP   | single-cell multi-omics | [Source](https://link.springer.com/article/10.1186/s13059-021-02565-y) |
|   STAGATE   |  spatial transcriptome  | [Source](https://www.nature.com/articles/s41467-022-29439-6) |
|   SpaGCN    |  spatial transcriptome  | [Source](https://www.nature.com/articles/s41592-021-01255-8) |



## 📩Contact

Mingxuan Li: 3123154029@stu.xjtu.edu.cn

## 📕Reference

Li, M., Sun, P., Luo, Y. *et al.* SpatialCOC: an integrative framework for spatial continuous mapping and cross-omics correction in spatial multi-omics data. *Nat Commun* (2026). https://doi.org/10.1038/s41467-026-71882-2
