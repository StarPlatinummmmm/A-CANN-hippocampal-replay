# Reference data

The journal [Source Data workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC12868804.1/41467_2025_68042_MOESM4_ESM.xlsx) accompanies [Ji, Chu, Dong et al. (2026)](https://doi.org/10.1038/s41467-025-68042-3), published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The file is stored unchanged as `source.xlsx`. The reader checks its SHA-256 digest, extracts numeric tables and recomputes correlations and paired comparisons. Figures use new layouts.

Three small arrays come from the [author release v1.0](https://github.com/ZilongJi/AdaptiveAttractorForSequences/tree/v1.0), archived on [Zenodo](https://doi.org/10.5281/zenodo.17488344).

| File | Original path | Use |
| --- | --- | --- |
| `Alpha.npy` | `data/Alpha.npy` | 21 noise levels × 11 distances to threshold × 10 fits |
| `Fig8_U_V.npz` | `Data/Fig8_U_V.npz` | Drive and adaptation profiles |
| `Fig8_m_d.npz` | `Data/Fig8_m_d.npz` | Mean and standard deviation of spatial offset |

The experimental summaries derive from [CRCNS hc-6](https://doi.org/10.6080/K0NK3BZJ). The workbook contains paired values for sessions or animals and session means by displacement bin. Repeating ripple detection, sleep classification and spike decoding requires the original recordings.
