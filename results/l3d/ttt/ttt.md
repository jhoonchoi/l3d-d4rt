# Test-time fine-tuning (TTT) vs the unadapted model (OpenD4RT 48CLIP, clip [0, 48))

`scripts/l3d/run_ttt_compare.py --base output/l3d/dumps/OpenD4RT_48CLIP_9Mix_NoCropAUG_T48 --run cs_lr3e-6_d0.03=output/l3d/dumps/ttt_test_cs_lr3e-6_d0.03 --run gt_lr3e-6_d0.03=output/l3d/dumps/ttt_test_gt_lr3e-6_d0.03 --subsets adt_mini,po_mini,ds_mini --out results/l3d/ttt --workers 4 --cache output/l3d/ttt_cache_test.pkl` (338 s; code `l3d/ttt.py`, `scripts/l3d/run_ttt_compare.py`). Paired over the
clips in both dumps, with 95% CIs from 1000 resamples of the clips. Error measures: relative change (negative = lower
error); APD: difference (positive = better). Camera-frame parts are RMS over points; T/S/C parts are mean squared
3D error per cell (design 1, / depth).

## cs_lr3e-6_d0.03

Settings: `{"loss": "camera_swap", "steps": 100, "lr": 3e-06, "warmup": 20, "params": "decoder", "pairs": 8, "pixels": 192, "distill_queries": 1024, "lam_cs": 1.0, "lam_distill": 0.03, "psi": "huber", "grad_clip": 1.0, "amp": null, "seed": 0}`

| Measure | `adt_mini` | `po_mini` | `ds_mini` |
| --- | ---: | ---: | ---: |
| clips | 40 | 40 | 40 |
| APD, camera 0 (upstream) | +0.0006 [-0.0028, +0.0045] | +0.0009 [-0.0014, +0.0033] | -0.0004 [-0.0019, +0.0014] |
| EPE, camera 0 (upstream) | -0.8% [-2.3, +0.5] | -0.8% [-1.4, -0.1] | -0.1% [-0.5, +0.4] |
| APD, own camera | -0.0025 [-0.0056, +0.0001] | -0.0006 [-0.0018, +0.0006] | -0.0005 [-0.0014, +0.0005] |
| EPE, own camera | -0.5% [-1.4, +0.6] | -0.4% [-0.8, +0.1] | -0.0% [-0.4, +0.3] |
| self-frame squared error | -3.8% [-6.9, -1.2] | -2.5% [-4.2, -0.5] | -1.0% [-1.9, -0.1] |
| self-frame depth error (RMS log ratio) | +0.4% [-2.5, +3.1] | -0.6% [-1.3, +0.3] | -0.5% [-0.9, -0.1] |
| camera-frame error, total | +2.4% [-14.2, +12.2] | -2.2% [-4.9, -0.0] | -7.4% [-12.9, -2.0] |
| camera-frame error, rigid gauge part | +2.7% [-14.2, +12.5] | +1.6% [-0.2, +3.9] | +3.2% [+1.0, +5.4] |
| camera-frame error, non-rigid part (camera swap's target) | -14.9% [-15.1, -1.1] | -12.0% [-17.2, -6.3] | -12.6% [-19.7, -4.9] |
| camera-swap residual (label-free, grid) | -38.4% [-43.7, -33.0] | -39.1% [-42.1, -36.0] | -36.6% [-37.9, -35.3] |
| pose error, rotation (Umeyama, grid) | +1.5% [-0.7, +3.7] | +3.2% [+0.7, +5.6] | -1.2% [-4.1, +2.1] |
| pose error, translation (Umeyama, grid) | -2.6% [-7.2, +3.2] | +5.2% [-2.9, +20.6] | +23.9% [+15.8, +33.1] |
| 3D error, shared part T (design 1) | +7.5% [-2.2, +18.9] | -0.4% [-6.3, +34.1] | -1.5% [-2.5, -0.5] |
| 3D error, source part S | +19.7% [-6.6, +24.5] | +3.9% [-3.8, +4.2] | -3.1% [-5.8, -0.3] |
| 3D error, camera part C | +31.7% [+5.7, +36.0] | +57.3% [-5.3, +61.2] | -14.6% [-21.3, -7.9] |
| 3D error, total (design 1) | +8.8% [-1.9, +20.3] | +1.0% [-4.5, +35.4] | -1.7% [-2.7, -0.7] |
| share of 3D error, T (base -> run) | 0.941 -> 0.930 | 0.842 -> 0.830 | 0.906 -> 0.907 |
| share of 3D error, S (base -> run) | 0.011 -> 0.012 | 0.145 -> 0.149 | 0.092 -> 0.091 |
| share of 3D error, C (base -> run) | 0.048 -> 0.058 | 0.012 -> 0.019 | 0.001 -> 0.001 |

TTT diagnostics (mean over clips; label-free except under gt_pose):

| Diagnostic | `adt_mini` | `po_mini` | `ds_mini` |
| --- | ---: | ---: | ---: |
| probe_res_median_before | 0.0066 | 0.0029 | 0.0016 |
| probe_res_median_after | 0.0033 | 0.0013 | 0.0009 |
| probe_depth_ratio_median | 0.9984 | 0.9999 | 1.0002 |
| probe_drift_rel_median | 0.0095 | 0.0037 | 0.0030 |
| probe_drift_px_median | 0.5220 | 0.3471 | 0.3118 |
| seconds | 45.2427 | 45.1789 | 45.1670 |

## gt_lr3e-6_d0.03

Settings: `{"loss": "gt_pose", "steps": 100, "lr": 3e-06, "warmup": 20, "params": "decoder", "pairs": 8, "pixels": 192, "distill_queries": 1024, "lam_cs": 1.0, "lam_distill": 0.03, "psi": "huber", "grad_clip": 1.0, "amp": null, "seed": 0}`

| Measure | `adt_mini` | `po_mini` | `ds_mini` |
| --- | ---: | ---: | ---: |
| clips | 40 | 40 | 40 |
| APD, camera 0 (upstream) | +0.0225 [+0.0046, +0.0458] | +0.0064 [+0.0018, +0.0117] | -0.0004 [-0.0020, +0.0015] |
| EPE, camera 0 (upstream) | -8.8% [-16.1, -1.7] | -1.7% [-2.9, -0.5] | +0.1% [-0.3, +0.4] |
| APD, own camera | -0.0105 [-0.0269, +0.0000] | +0.0027 [-0.0017, +0.0081] | +0.0004 [-0.0004, +0.0011] |
| EPE, own camera | +3.1% [-1.2, +9.9] | -0.7% [-2.0, +0.3] | -0.1% [-0.3, +0.2] |
| self-frame squared error | +7.8% [-5.4, +30.8] | -1.2% [-2.4, +0.1] | -0.1% [-0.7, +0.5] |
| self-frame depth error (RMS log ratio) | +8.3% [-3.0, +30.4] | +0.3% [-0.5, +1.2] | -0.2% [-0.5, +0.1] |
| camera-frame error, total | -52.6% [-70.1, +59.0] | -45.4% [-51.8, -37.0] | -29.3% [-33.9, -24.8] |
| camera-frame error, rigid gauge part | -58.9% [-71.2, +58.9] | -63.7% [-70.3, -58.4] | -67.7% [-70.3, -64.9] |
| camera-frame error, non-rigid part (camera swap's target) | +68.1% [-25.3, +110.2] | -16.5% [-21.8, -11.5] | -17.4% [-22.4, -12.3] |
| camera-swap residual (label-free, grid) | -25.3% [-30.9, -19.4] | -25.1% [-30.2, -19.8] | -34.7% [-35.7, -33.6] |
| pose error, rotation (Umeyama, grid) | -44.4% [-52.2, -36.7] | -52.7% [-58.2, -47.3] | -73.2% [-74.5, -71.8] |
| pose error, translation (Umeyama, grid) | -44.4% [-63.0, -25.2] | -59.3% [-68.2, -51.3] | -67.8% [-70.0, -65.3] |
| 3D error, shared part T (design 1) | +251.0% [-7.8, +448.1] | -21.2% [-21.5, -0.5] | -0.9% [-2.0, +0.2] |
| 3D error, source part S | +28.5% [-3.6, +104.4] | +49.7% [-6.6, +52.2] | -3.1% [-7.0, +0.2] |
| 3D error, camera part C | -26.1% [-81.7, +95.8] | -81.7% [-82.9, -76.3] | -66.6% [-71.9, -61.0] |
| 3D error, total (design 1) | +235.3% [-12.3, +440.1] | -11.8% [-25.0, -3.1] | -1.2% [-2.4, -0.0] |
| share of 3D error, T (base -> run) | 0.941 -> 0.985 | 0.842 -> 0.752 | 0.906 -> 0.908 |
| share of 3D error, S (base -> run) | 0.011 -> 0.004 | 0.145 -> 0.245 | 0.092 -> 0.091 |
| share of 3D error, C (base -> run) | 0.048 -> 0.011 | 0.012 -> 0.003 | 0.001 -> 0.000 |

TTT diagnostics (mean over clips; label-free except under gt_pose):

| Diagnostic | `adt_mini` | `po_mini` | `ds_mini` |
| --- | ---: | ---: | ---: |
| probe_res_median_before | 0.0301 | 0.0131 | 0.0037 |
| probe_res_median_after | 0.0105 | 0.0032 | 0.0011 |
| probe_depth_ratio_median | 0.9919 | 0.9983 | 0.9998 |
| probe_drift_rel_median | 0.0236 | 0.0091 | 0.0033 |
| probe_drift_px_median | 0.4739 | 0.4015 | 0.2784 |
| seconds | 44.7582 | 44.6889 | 44.7020 |

