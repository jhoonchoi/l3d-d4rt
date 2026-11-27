# Robust T* fits vs plain Umeyama (OpenD4RT 48CLIP, clip [0, 48))

`scripts/l3d/run_a4_robust.py --workers 8` (177 s; code `l3d/pose_robust.py`). Per camera pair `(t, c)`, `T*: t -> c` (SE(3)) from the same outputs, scaled by the clip scale; errors against the GT relative pose, translation over the clip's median GT depth. RQ3 predicts pose error falls only as far as fewer outliers improve the fit; the oracle (drop the 20% of points with the largest GT error) bounds that.

- Ratios are per pair, method / plain Umeyama (< 1: better). *Geo-mean ratio* is the mean over clips of each clip's mean log ratio, with a 95% CI from resampling clips.

| Subset | Points | Pairs | Method | rot err (deg) | trans err / depth | median trans ratio | geo-mean trans ratio (95% CI) | geo-mean rot ratio (95% CI) | beats Umeyama (trans) |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- | ---: |
| `adt_mini` | grid (design 2) | 6850 | Umeyama (A4) | 0.504 | 0.0137 | 1.000 | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | n/a |
| | | | trim 20% by residual | 0.501 | 0.0146 | 1.046 | 1.057 (1.038 to 1.075) | 1.003 (0.990 to 1.018) | 0.29 |
| | | | IRLS Huber | 0.502 | 0.0145 | 1.033 | 1.051 (1.033 to 1.070) | 1.002 (0.988 to 1.017) | 0.29 |
| | | | IRLS Cauchy | 0.502 | 0.0151 | 1.057 | 1.091 (1.063 to 1.119) | 1.005 (0.988 to 1.024) | 0.27 |
| | | | exp(conf) weights | 0.499 | 0.0136 | 1.007 | 1.001 (0.987 to 1.014) | 0.998 (0.988 to 1.008) | 0.44 |
| `adt_mini` | tracks (design 1) | 18799 | Umeyama (A4) | 0.814 | 0.0238 | 1.000 | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | n/a |
| | | | trim 20% by residual | 0.806 | 0.0236 | 1.007 | 1.005 (0.985 to 1.024) | 0.994 (0.981 to 1.007) | 0.45 |
| | | | IRLS Huber | 0.800 | 0.0237 | 1.004 | 1.007 (0.988 to 1.025) | 0.985 (0.973 to 0.995) | 0.46 |
| | | | IRLS Cauchy | 0.799 | 0.0239 | 1.008 | 1.019 (0.992 to 1.048) | 0.982 (0.965 to 0.997) | 0.45 |
| | | | exp(conf) weights | 0.820 | 0.0243 | 1.006 | 1.017 (1.006 to 1.028) | 1.006 (1.000 to 1.012) | 0.45 |
| | | | oracle: trim 20% by GT error | 0.827 | 0.0235 | 1.004 | 1.001 (0.983 to 1.018) | 1.045 (1.013 to 1.082) | 0.48 |
| `po_mini` | grid (design 2) | 6850 | Umeyama (A4) | 0.299 | 0.0066 | 1.000 | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | n/a |
| | | | trim 20% by residual | 0.296 | 0.0068 | 1.013 | 1.008 (0.992 to 1.024) | 0.990 (0.982 to 0.998) | 0.44 |
| | | | IRLS Huber | 0.297 | 0.0067 | 1.008 | 0.997 (0.981 to 1.012) | 0.987 (0.977 to 0.995) | 0.46 |
| | | | IRLS Cauchy | 0.296 | 0.0068 | 1.014 | 1.011 (0.990 to 1.033) | 0.986 (0.975 to 0.996) | 0.44 |
| | | | exp(conf) weights | 0.299 | 0.0067 | 1.008 | 0.998 (0.984 to 1.010) | 0.995 (0.987 to 1.001) | 0.45 |
| `po_mini` | tracks (design 1) | 18800 | Umeyama (A4) | 0.442 | 0.0107 | 1.000 | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | n/a |
| | | | trim 20% by residual | 0.431 | 0.0105 | 0.995 | 0.957 (0.936 to 0.979) | 0.967 (0.954 to 0.980) | 0.52 |
| | | | IRLS Huber | 0.427 | 0.0104 | 0.994 | 0.947 (0.926 to 0.968) | 0.959 (0.946 to 0.971) | 0.54 |
| | | | IRLS Cauchy | 0.429 | 0.0105 | 0.995 | 0.953 (0.930 to 0.977) | 0.961 (0.948 to 0.975) | 0.52 |
| | | | exp(conf) weights | 0.447 | 0.0110 | 1.011 | 1.011 (0.995 to 1.028) | 1.013 (1.002 to 1.026) | 0.45 |
| | | | oracle: trim 20% by GT error | 0.438 | 0.0106 | 0.996 | 0.967 (0.948 to 0.986) | 0.980 (0.969 to 0.991) | 0.52 |
| `ds_mini` | grid (design 2) | 6850 | Umeyama (A4) | 0.119 | 0.0017 | 1.000 | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | n/a |
| | | | trim 20% by residual | 0.116 | 0.0016 | 0.999 | 0.993 (0.977 to 1.007) | 0.984 (0.974 to 0.993) | 0.50 |
| | | | IRLS Huber | 0.116 | 0.0016 | 0.997 | 0.985 (0.971 to 0.999) | 0.983 (0.974 to 0.992) | 0.52 |
| | | | IRLS Cauchy | 0.117 | 0.0016 | 1.000 | 0.995 (0.977 to 1.012) | 0.984 (0.972 to 0.995) | 0.50 |
| | | | exp(conf) weights | 0.117 | 0.0017 | 1.004 | 1.002 (0.988 to 1.015) | 0.988 (0.980 to 0.995) | 0.48 |
| `ds_mini` | tracks (design 1) | 18800 | Umeyama (A4) | 0.196 | 0.0031 | 1.000 | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | n/a |
| | | | trim 20% by residual | 0.188 | 0.0028 | 0.970 | 0.911 (0.884 to 0.932) | 0.952 (0.933 to 0.966) | 0.58 |
| | | | IRLS Huber | 0.186 | 0.0028 | 0.970 | 0.897 (0.869 to 0.920) | 0.944 (0.926 to 0.959) | 0.61 |
| | | | IRLS Cauchy | 0.188 | 0.0028 | 0.968 | 0.903 (0.874 to 0.926) | 0.948 (0.928 to 0.964) | 0.58 |
| | | | exp(conf) weights | 0.195 | 0.0030 | 0.999 | 0.969 (0.940 to 0.996) | 0.995 (0.977 to 1.011) | 0.50 |
| | | | oracle: trim 20% by GT error | 0.191 | 0.0029 | 0.988 | 0.937 (0.912 to 0.959) | 0.969 (0.952 to 0.981) | 0.54 |

GT motion per pair (median): `adt_mini` grid (design 2): 3.62 deg, 0.0439 depth; `adt_mini` tracks (design 1): 7.44 deg, 0.0948 depth; `po_mini` grid (design 2): 1.11 deg, 0.0113 depth; `po_mini` tracks (design 1): 1.70 deg, 0.0172 depth; `ds_mini` grid (design 2): 0.22 deg, 0.0034 depth; `ds_mini` tracks (design 1): 0.52 deg, 0.0089 depth.
