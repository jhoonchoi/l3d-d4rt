# Field of view: fitted focal lengths and a focal correction (OpenD4RT 48CLIP, clip [0, 48))

`scripts/l3d/run_focal_fix.py --workers 5` (964 s; code `scripts/l3d/run_focal_fix.py`). Focal lengths are fitted per clip
from the model's own design-2 self-frame outputs (label-free, `l3d.check_rows.fit_K`). Every subset has square
pixels, so `fy / fx` far from 1 is a label-free sign of a wrong field of view along one axis.

## Fitted focal lengths (median over clips [p10, p90])

| Measure | `adt_mini` | `po_mini` | `pstudio_mini` | `ds_mini` |
| --- | ---: | ---: | ---: | ---: |
| clips | 50 | 50 | 50 | 50 |
| fx fit / fx GT | 0.970 [0.919, 1.132] | 1.025 [0.968, 1.171] | 1.020 [0.844, 1.112] | 1.001 [0.995, 1.009] |
| fy fit / fy GT | 1.178 [1.009, 1.534] | 1.030 [0.957, 1.184] | 1.031 [0.842, 1.126] | 0.995 [0.990, 1.002] |
| fy fit / fx fit (label-free) | 1.202 [1.097, 1.376] | 1.007 [0.970, 1.025] | 1.008 [0.988, 1.029] | 0.994 [0.986, 1.004] |
| clips with abs(fy/fx - 1) > 0.05 | 98% | 2% | 2% | 0% |
| vertical / horizontal squash vs GT, self-frame outputs (uses GT) | 0.845 [0.725, 0.936] | 0.998 [0.979, 1.032] | 1.012 [0.913, 1.099] | 1.005 [0.996, 1.016] |
| same, camera-0 outputs of frames t >= 8 (uses GT) | 0.855 [0.720, 0.955] | 0.998 [0.980, 1.035] | 1.018 [0.876, 1.133] | 1.007 [0.995, 1.017] |

`fy fit / fy GT` above 1 means the model's vertical focal length is too long: its points sit too close to the
optical axis vertically (field of view too narrow). The squash rows check this against GT on design 0: the
median ratio of the model's to the GT's `y / z`, over the same for `x` (below 1: squashed vertically). Similar
values in the two rows mean outputs decoded in another frame's camera carry the same squash, so one
correction per clip applies to every output.

## Correction `square`: square pixels (label-free): y *= fy_fit / fx_fit

Paired per clip against the unedited table (same measures and conventions as `results/l3d/ttt/ttt.md`).
Error measures: relative change (negative = lower error); APD: difference (positive = better).

| Measure | `adt_mini` | `po_mini` | `pstudio_mini` | `ds_mini` |
| --- | ---: | ---: | ---: | ---: |
| APD, camera 0 (upstream) | +0.0468 [+0.0297, +0.0681] | +0.0033 [+0.0020, +0.0046] | -0.0012 [-0.0039, +0.0007] | -0.0007 [-0.0013, -0.0003] |
| EPE, camera 0 (upstream) | -15.5% [-21.4, -10.0] | -0.8% [-1.0, -0.5] | +0.0% [-0.7, +0.7] | +0.2% [+0.1, +0.4] |
| APD, own camera | +0.0457 [+0.0292, +0.0657] | +0.0031 [+0.0020, +0.0044] | -0.0009 [-0.0036, +0.0010] | -0.0006 [-0.0012, -0.0002] |
| EPE, own camera | -17.1% [-23.5, -11.3] | -0.8% [-1.0, -0.5] | -0.0% [-0.7, +0.7] | +0.2% [+0.1, +0.4] |
| self-frame squared error | -16.7% [-26.5, -9.1] | -0.3% [-0.5, -0.2] | -0.2% [-1.2, +1.0] | +0.1% [+0.0, +0.2] |
| self-frame depth error (RMS log ratio) | -1.8% [-4.1, +0.0] | +0.0% [-0.0, +0.0] | +0.1% [-0.1, +0.2] | +0.0% [+0.0, +0.1] |
| camera-frame error, total | -2.9% [-5.1, +46.3] | -0.4% [-0.8, -0.1] | +0.1% [+0.0, +0.3] | +0.1% [-0.0, +0.2] |
| camera-frame error, rigid gauge part | -3.1% [-5.1, +46.1] | -0.5% [-1.0, -0.1] | +0.1% [+0.0, +0.3] | +0.2% [-0.0, +0.5] |
| camera-frame error, non-rigid part (camera swap's target) | +4.5% [-1.8, +53.6] | -0.1% [-0.2, -0.0] | +0.0% [-0.0, +0.1] | -0.0% [-0.0, +0.0] |
| camera-swap residual (label-free, grid) | +21.4% [+16.0, +26.7] | -0.2% [-0.5, +0.0] | n/a | -0.1% [-0.2, +0.0] |
| pose error, rotation (Umeyama, grid) | -3.7% [-8.2, +2.5] | -0.4% [-0.6, -0.2] | n/a | -0.0% [-0.1, +0.1] |
| pose error, translation (Umeyama, grid) | -9.5% [-13.7, -4.6] | -1.4% [-2.4, -0.5] | n/a | +0.0% [-0.1, +0.1] |
| 3D error, shared part T (design 1) | -28.2% [-47.4, -5.3] | -0.3% [-2.2, +0.1] | +0.0% [-0.7, +0.9] | +0.1% [+0.0, +0.1] |
| 3D error, source part S | +5.0% [-4.2, +7.1] | +0.1% [+0.0, +0.1] | +0.1% [+0.0, +0.3] | +0.0% [-0.0, +0.0] |
| 3D error, camera part C | +89.4% [-9.8, +114.7] | -5.9% [-6.8, -0.1] | +0.1% [-0.0, +0.5] | +0.1% [-0.0, +0.4] |
| 3D error, total (design 1) | -22.2% [-33.5, -4.7] | -0.3% [-2.5, +0.1] | +0.0% [-0.5, +0.7] | +0.1% [+0.0, +0.1] |
| share of 3D error, T (base -> corrected) | 0.941 -> 0.868 | 0.840 -> 0.841 | 0.752 -> 0.752 | 0.904 -> 0.904 |
| share of 3D error, S (base -> corrected) | 0.011 -> 0.015 | 0.145 -> 0.146 | 0.233 -> 0.233 | 0.094 -> 0.094 |
| share of 3D error, C (base -> corrected) | 0.048 -> 0.116 | 0.013 -> 0.012 | 0.014 -> 0.014 | 0.001 -> 0.001 |
| clips whose self-frame error drops | 69% | 66% | 48% | 30% |
| Spearman: abs(log fy/fx) vs self-frame error change | -0.592 | -0.134 | -0.096 | 0.473 |

Per clip, `square`: median change over clips (share of clips that get better). Pooled and mean
changes above can be carried by one or two heavy-tailed clips; these cannot.

| Measure | `adt_mini` | `po_mini` | `pstudio_mini` | `ds_mini` |
| --- | ---: | ---: | ---: | ---: |
| APD, camera 0 (upstream) | +0.0158 (90%) | +0.0025 (76%) | -0.0000 (42%) | -0.0003 (34%) |
| EPE, camera 0 (upstream) | -9.5% (80%) | -0.7% (74%) | +0.1% (36%) | +0.1% (28%) |
| APD, own camera | +0.0151 (88%) | +0.0025 (76%) | +0.0000 (50%) | -0.0003 (30%) |
| EPE, own camera | -13.7% (80%) | -0.7% (76%) | +0.1% (44%) | +0.1% (30%) |
| self-frame squared error | -10.3% (69%) | -0.2% (66%) | +0.0% (48%) | +0.1% (30%) |
| self-frame depth error (RMS log ratio) | -0.9% (59%) | +0.0% (44%) | +0.0% (40%) | +0.0% (42%) |
| camera-frame error, total | +5.9% (42%) | -0.1% (68%) | +0.1% (32%) | -0.0% (50%) |
| camera-frame error, rigid gauge part | +3.9% (44%) | -0.4% (72%) | +0.1% (32%) | +0.0% (44%) |
| camera-frame error, non-rigid part (camera swap's target) | +34.4% (16%) | -0.0% (56%) | +0.1% (32%) | -0.0% (70%) |
| camera-swap residual (label-free, grid) | +19.3% (6%) | -0.0% (54%) | n/a | -0.1% (66%) |
| pose error, rotation (Umeyama, grid) | -5.7% (76%) | -0.2% (72%) | n/a | -0.0% (68%) |
| pose error, translation (Umeyama, grid) | +1.6% (48%) | -0.1% (66%) | n/a | +0.0% (48%) |
| 3D error, shared part T (design 1) | -10.3% (74%) | -0.3% (68%) | +0.0% (50%) | +0.0% (42%) |
| 3D error, source part S | +2.0% (28%) | +0.0% (34%) | +0.1% (36%) | -0.0% (68%) |
| 3D error, camera part C | -2.7% (56%) | -0.1% (60%) | +0.1% (34%) | +0.0% (46%) |
| 3D error, total (design 1) | -7.2% (74%) | -0.1% (66%) | +0.0% (48%) | +0.0% (42%) |

## Correction `oracle_k`: GT focal lengths (oracle, not label-free): x *= fx_fit / fx_gt, y *= fy_fit / fy_gt

Paired per clip against the unedited table (same measures and conventions as `results/l3d/ttt/ttt.md`).
Error measures: relative change (negative = lower error); APD: difference (positive = better).

| Measure | `adt_mini` | `po_mini` | `pstudio_mini` | `ds_mini` |
| --- | ---: | ---: | ---: | ---: |
| APD, camera 0 (upstream) | +0.0783 [+0.0509, +0.1096] | +0.0547 [+0.0407, +0.0707] | +0.0501 [+0.0309, +0.0740] | +0.0001 [-0.0007, +0.0011] |
| EPE, camera 0 (upstream) | -25.4% [-34.7, -17.3] | -12.2% [-16.7, -8.6] | -17.5% [-24.6, -10.9] | -0.1% [-0.3, +0.2] |
| APD, own camera | +0.0723 [+0.0465, +0.1020] | +0.0550 [+0.0404, +0.0719] | +0.0544 [+0.0357, +0.0767] | +0.0004 [-0.0005, +0.0016] |
| EPE, own camera | -26.3% [-35.1, -18.0] | -12.8% [-17.4, -9.0] | -19.2% [-26.4, -12.7] | -0.1% [-0.4, +0.1] |
| self-frame squared error | -20.8% [-33.4, -11.0] | -5.0% [-7.9, -3.0] | -22.4% [-36.2, -12.4] | -0.0% [-0.2, +0.2] |
| self-frame depth error (RMS log ratio) | -2.7% [-5.4, -0.7] | +0.2% [-0.6, +0.9] | +2.2% [+0.6, +3.9] | +0.0% [-0.1, +0.1] |
| camera-frame error, total | -6.6% [-7.1, +42.7] | +0.4% [-4.9, +4.4] | +3.5% [-0.1, +5.4] | +0.1% [-0.0, +0.3] |
| camera-frame error, rigid gauge part | -9.3% [-10.0, +42.4] | -1.1% [-9.7, +4.6] | +3.8% [+0.0, +5.8] | +0.1% [-0.3, +0.6] |
| camera-frame error, non-rigid part (camera swap's target) | +76.9% [+5.9, +79.9] | +4.3% [+1.1, +8.9] | +1.0% [-0.9, +2.1] | +0.0% [-0.0, +0.2] |
| camera-swap residual (label-free, grid) | +42.3% [+29.8, +57.6] | +15.3% [+8.7, +21.7] | n/a | +0.1% [-0.1, +0.3] |
| pose error, rotation (Umeyama, grid) | +3.4% [-5.1, +15.2] | +7.7% [+1.5, +13.8] | n/a | +0.0% [-0.1, +0.2] |
| pose error, translation (Umeyama, grid) | -20.0% [-33.6, -2.4] | +14.5% [+4.3, +27.0] | n/a | +0.1% [-0.0, +0.3] |
| 3D error, shared part T (design 1) | -17.4% [-36.5, -1.3] | -10.8% [-56.2, -2.5] | -16.7% [-26.3, -9.7] | -0.0% [-0.3, +0.1] |
| 3D error, source part S | +4.9% [-2.3, +6.5] | -1.4% [-1.5, +0.6] | +0.4% [-2.6, +1.5] | +0.0% [-0.0, +0.1] |
| 3D error, camera part C | +79.0% [-17.2, +80.7] | +116.7% [-7.1, +135.3] | +5.6% [-0.6, +8.9] | +0.1% [-0.2, +0.5] |
| 3D error, total (design 1) | -12.5% [-26.5, +0.2] | -7.7% [-38.8, -2.4] | -12.4% [-21.9, -6.1] | -0.0% [-0.3, +0.1] |
| share of 3D error, T (base -> corrected) | 0.941 -> 0.889 | 0.840 -> 0.813 | 0.752 -> 0.715 | 0.904 -> 0.904 |
| share of 3D error, S (base -> corrected) | 0.011 -> 0.013 | 0.145 -> 0.155 | 0.233 -> 0.267 | 0.094 -> 0.094 |
| share of 3D error, C (base -> corrected) | 0.048 -> 0.098 | 0.013 -> 0.031 | 0.014 -> 0.017 | 0.001 -> 0.001 |
| clips whose self-frame error drops | 80% | 86% | 80% | 34% |
| Spearman: abs(log fy/fx) vs self-frame error change | -0.493 | 0.271 | 0.123 | -0.100 |

Per clip, `oracle_k`: median change over clips (share of clips that get better). Pooled and mean
changes above can be carried by one or two heavy-tailed clips; these cannot.

| Measure | `adt_mini` | `po_mini` | `pstudio_mini` | `ds_mini` |
| --- | ---: | ---: | ---: | ---: |
| APD, camera 0 (upstream) | +0.0324 (96%) | +0.0306 (92%) | +0.0195 (76%) | -0.0003 (42%) |
| EPE, camera 0 (upstream) | -20.0% (98%) | -4.4% (90%) | -8.7% (76%) | +0.0% (50%) |
| APD, own camera | +0.0299 (88%) | +0.0343 (96%) | +0.0254 (78%) | -0.0002 (42%) |
| EPE, own camera | -19.1% (92%) | -6.0% (92%) | -10.9% (76%) | +0.0% (48%) |
| self-frame squared error | -17.0% (80%) | -1.9% (86%) | -12.5% (80%) | +0.1% (34%) |
| self-frame depth error (RMS log ratio) | -1.7% (57%) | -0.0% (56%) | +0.4% (40%) | +0.0% (40%) |
| camera-frame error, total | -11.8% (60%) | -0.6% (66%) | +1.9% (40%) | +0.0% (50%) |
| camera-frame error, rigid gauge part | -16.6% (62%) | -1.7% (68%) | +1.9% (40%) | +0.1% (42%) |
| camera-frame error, non-rigid part (camera swap's target) | +53.0% (10%) | +0.4% (38%) | +1.2% (42%) | -0.0% (56%) |
| camera-swap residual (label-free, grid) | +29.8% (8%) | +3.5% (26%) | n/a | -0.1% (58%) |
| pose error, rotation (Umeyama, grid) | -4.8% (72%) | -0.2% (58%) | n/a | -0.1% (62%) |
| pose error, translation (Umeyama, grid) | -3.9% (62%) | +0.7% (36%) | n/a | -0.1% (54%) |
| 3D error, shared part T (design 1) | -19.8% (86%) | -2.5% (88%) | -13.5% (78%) | -0.0% (50%) |
| 3D error, source part S | +0.7% (42%) | +0.1% (42%) | +0.8% (42%) | -0.0% (54%) |
| 3D error, camera part C | -9.1% (64%) | -0.5% (64%) | +0.4% (44%) | +0.1% (40%) |
| 3D error, total (design 1) | -16.1% (86%) | -1.5% (90%) | -13.0% (76%) | -0.0% (52%) |

Base values (unedited, mean over clips): `adt_mini` APD camera 0 0.7341; `po_mini` APD camera 0 0.6897; `pstudio_mini` APD camera 0 0.8105; `ds_mini` APD camera 0 0.7261.
