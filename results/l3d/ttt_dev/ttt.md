# Test-time fine-tuning (TTT) vs the unadapted model (OpenD4RT 48CLIP, clip [0, 48))

`scripts/l3d/run_ttt_compare.py --base output/l3d/dumps/OpenD4RT_48CLIP_9Mix_NoCropAUG_T48 --run zero=output/l3d/dumps/ttt_dev_zero --run cs_lr3e-6_d0.1=output/l3d/dumps/ttt_dev_cs_lr3e-6_d0.1 --run cs_lr1e-6_d0.1=output/l3d/dumps/ttt_dev_cs_lr1e-6_d0.1 --run cs_lr3e-6_d0.03=output/l3d/dumps/ttt_dev_cs_lr3e-6_d0.03 --run cs_lr3e-6_d0.1_s200=output/l3d/dumps/ttt_dev_cs_lr3e-6_d0.1_s200 --subsets po_mini,ds_mini --out results/l3d/ttt_dev --workers 2 --cache output/l3d/ttt_cache_dev.pkl` (190 s; code `l3d/ttt.py`, `scripts/l3d/run_ttt_compare.py`). Paired over the
clips in both dumps, with 95% CIs from 1000 resamples of the clips. Error measures: relative change (negative = lower
error); APD: difference (positive = better). Camera-frame parts are RMS over points; T/S/C parts are mean squared
3D error per cell (design 1, / depth).

## zero

Settings: `{"loss": "camera_swap", "steps": 0, "lr": 3e-06, "warmup": 20, "params": "decoder", "pairs": 8, "pixels": 192, "distill_queries": 1024, "lam_cs": 1.0, "lam_distill": 0.1, "psi": "huber", "grad_clip": 1.0, "amp": null, "seed": 0}`

| Measure | `po_mini` | `ds_mini` |
| --- | ---: | ---: |
| clips | 10 | 10 |
| APD, camera 0 (upstream) | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| EPE, camera 0 (upstream) | +0.0% [+0.0, +0.0] | +0.0% [+0.0, +0.0] |
| APD, own camera | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| EPE, own camera | +0.0% [+0.0, +0.0] | +0.0% [+0.0, +0.0] |
| self-frame squared error | +0.0% [+0.0, +0.0] | +0.0% [+0.0, +0.0] |
| self-frame depth error (RMS log ratio) | +0.0% [+0.0, +0.0] | +0.0% [+0.0, +0.0] |
| camera-frame error, total | +0.0% [+0.0, +0.0] | +0.0% [+0.0, +0.0] |
| camera-frame error, rigid gauge part | +0.0% [+0.0, +0.0] | +0.0% [+0.0, +0.0] |
| camera-frame error, non-rigid part (camera swap's target) | +0.0% [+0.0, +0.0] | +0.0% [+0.0, +0.0] |
| camera-swap residual (label-free, grid) | -0.0% [-0.0, +0.0] | +0.0% [+0.0, +0.0] |
| pose error, rotation (Umeyama, grid) | +0.0% [+0.0, +0.0] | +0.0% [+0.0, +0.0] |
| pose error, translation (Umeyama, grid) | +0.0% [+0.0, +0.0] | +0.0% [+0.0, +0.0] |
| 3D error, shared part T (design 1) | +0.0% [+0.0, +0.0] | +0.0% [+0.0, +0.0] |
| 3D error, source part S | +0.0% [+0.0, +0.0] | +0.0% [+0.0, +0.0] |
| 3D error, camera part C | +0.0% [+0.0, +0.0] | +0.0% [+0.0, +0.0] |
| 3D error, total (design 1) | +0.0% [+0.0, +0.0] | +0.0% [+0.0, +0.0] |
| share of 3D error, T (base -> run) | 0.736 -> 0.736 | 0.894 -> 0.894 |
| share of 3D error, S (base -> run) | 0.189 -> 0.189 | 0.104 -> 0.104 |
| share of 3D error, C (base -> run) | 0.073 -> 0.073 | 0.002 -> 0.002 |

TTT diagnostics (mean over clips; label-free except under gt_pose):

| Diagnostic | `po_mini` | `ds_mini` |
| --- | ---: | ---: |
| probe_res_median_before | n/a | n/a |
| probe_res_median_after | n/a | n/a |
| probe_depth_ratio_median | n/a | n/a |
| probe_drift_rel_median | n/a | n/a |
| probe_drift_px_median | n/a | n/a |
| seconds | n/a | n/a |

## cs_lr3e-6_d0.1

Settings: `{"loss": "camera_swap", "steps": 100, "lr": 3e-06, "warmup": 20, "params": "decoder", "pairs": 8, "pixels": 192, "distill_queries": 1024, "lam_cs": 1.0, "lam_distill": 0.1, "psi": "huber", "grad_clip": 1.0, "amp": null, "seed": 0}`

| Measure | `po_mini` | `ds_mini` |
| --- | ---: | ---: |
| clips | 10 | 10 |
| APD, camera 0 (upstream) | +0.0026 [-0.0004, +0.0055] | -0.0028 [-0.0065, +0.0004] |
| EPE, camera 0 (upstream) | -1.6% [-3.4, -0.1] | +0.9% [+0.0, +2.1] |
| APD, own camera | +0.0017 [-0.0008, +0.0045] | -0.0030 [-0.0066, +0.0000] |
| EPE, own camera | -1.6% [-3.0, -0.2] | +0.7% [-0.1, +1.8] |
| self-frame squared error | -3.5% [-6.8, -0.5] | +0.3% [-0.3, +1.7] |
| self-frame depth error (RMS log ratio) | -1.1% [-3.4, +1.0] | +0.3% [-0.5, +1.4] |
| camera-frame error, total | -0.6% [-10.1, +1.9] | -0.5% [-11.1, +10.1] |
| camera-frame error, rigid gauge part | +1.9% [-8.4, +3.1] | +0.4% [-2.0, +3.3] |
| camera-frame error, non-rigid part (camera swap's target) | -11.3% [-16.1, -6.1] | -1.0% [-17.2, +15.1] |
| camera-swap residual (label-free, grid) | -29.4% [-32.8, -25.1] | -31.3% [-35.0, -26.9] |
| pose error, rotation (Umeyama, grid) | -2.8% [-6.2, +0.3] | +0.5% [-2.6, +3.4] |
| pose error, translation (Umeyama, grid) | -3.6% [-4.8, +8.1] | +5.7% [-0.8, +12.1] |
| 3D error, shared part T (design 1) | -4.8% [-6.6, -0.5] | -0.7% [-4.7, +2.8] |
| 3D error, source part S | -4.1% [-8.3, -0.6] | -5.7% [-15.2, +3.1] |
| 3D error, camera part C | +6.3% [-15.7, +6.9] | +2.5% [-7.2, +7.8] |
| 3D error, total (design 1) | -3.9% [-5.4, -1.0] | -1.2% [-5.7, +2.5] |
| share of 3D error, T (base -> run) | 0.736 -> 0.729 | 0.894 -> 0.898 |
| share of 3D error, S (base -> run) | 0.189 -> 0.189 | 0.104 -> 0.099 |
| share of 3D error, C (base -> run) | 0.073 -> 0.081 | 0.002 -> 0.002 |

TTT diagnostics (mean over clips; label-free except under gt_pose):

| Diagnostic | `po_mini` | `ds_mini` |
| --- | ---: | ---: |
| probe_res_median_before | 0.0031 | 0.0018 |
| probe_res_median_after | 0.0016 | 0.0010 |
| probe_depth_ratio_median | 1.0003 | 0.9998 |
| probe_drift_rel_median | 0.0032 | 0.0028 |
| probe_drift_px_median | 0.3590 | 0.2960 |
| seconds | 45.3127 | 45.0076 |

## cs_lr1e-6_d0.1

Settings: `{"loss": "camera_swap", "steps": 100, "lr": 1e-06, "warmup": 20, "params": "decoder", "pairs": 8, "pixels": 192, "distill_queries": 1024, "lam_cs": 1.0, "lam_distill": 0.1, "psi": "huber", "grad_clip": 1.0, "amp": null, "seed": 0}`

| Measure | `po_mini` | `ds_mini` |
| --- | ---: | ---: |
| clips | 10 | 10 |
| APD, camera 0 (upstream) | -0.0009 [-0.0050, +0.0018] | +0.0006 [-0.0011, +0.0021] |
| EPE, camera 0 (upstream) | -0.6% [-1.6, +0.1] | +0.0% [-0.3, +0.4] |
| APD, own camera | +0.0011 [-0.0001, +0.0022] | -0.0003 [-0.0011, +0.0004] |
| EPE, own camera | -0.8% [-1.3, -0.4] | +0.0% [-0.2, +0.4] |
| self-frame squared error | -1.4% [-2.3, -0.6] | +0.0% [-0.5, +1.2] |
| self-frame depth error (RMS log ratio) | -0.7% [-1.4, -0.0] | -0.0% [-0.4, +0.5] |
| camera-frame error, total | -0.2% [-8.8, +2.1] | -4.9% [-8.5, +0.4] |
| camera-frame error, rigid gauge part | +1.9% [-8.2, +3.1] | +1.8% [-0.7, +3.9] |
| camera-frame error, non-rigid part (camera swap's target) | -9.2% [-12.9, -5.6] | -8.9% [-13.7, +0.2] |
| camera-swap residual (label-free, grid) | -27.5% [-30.7, -23.6] | -31.5% [-34.1, -28.5] |
| pose error, rotation (Umeyama, grid) | -1.4% [-5.2, +1.5] | -2.6% [-5.2, -0.2] |
| pose error, translation (Umeyama, grid) | -7.3% [-8.6, +3.1] | +1.3% [-3.1, +6.7] |
| 3D error, shared part T (design 1) | -2.9% [-4.2, +0.1] | +2.5% [-0.7, +8.4] |
| 3D error, source part S | -1.1% [-3.2, +0.5] | -4.4% [-8.6, +0.2] |
| 3D error, camera part C | +5.5% [-13.7, +6.1] | -9.5% [-14.1, -1.8] |
| 3D error, total (design 1) | -1.9% [-2.7, -0.2] | +1.8% [-0.7, +6.1] |
| share of 3D error, T (base -> run) | 0.736 -> 0.729 | 0.894 -> 0.900 |
| share of 3D error, S (base -> run) | 0.189 -> 0.191 | 0.104 -> 0.097 |
| share of 3D error, C (base -> run) | 0.073 -> 0.079 | 0.002 -> 0.001 |

TTT diagnostics (mean over clips; label-free except under gt_pose):

| Diagnostic | `po_mini` | `ds_mini` |
| --- | ---: | ---: |
| probe_res_median_before | 0.0031 | 0.0018 |
| probe_res_median_after | 0.0017 | 0.0010 |
| probe_depth_ratio_median | 1.0001 | 0.9998 |
| probe_drift_rel_median | 0.0021 | 0.0013 |
| probe_drift_px_median | 0.1385 | 0.1054 |
| seconds | 45.1655 | 45.0362 |

## cs_lr3e-6_d0.03

Settings: `{"loss": "camera_swap", "steps": 100, "lr": 3e-06, "warmup": 20, "params": "decoder", "pairs": 8, "pixels": 192, "distill_queries": 1024, "lam_cs": 1.0, "lam_distill": 0.03, "psi": "huber", "grad_clip": 1.0, "amp": null, "seed": 0}`

| Measure | `po_mini` | `ds_mini` |
| --- | ---: | ---: |
| clips | 10 | 10 |
| APD, camera 0 (upstream) | -0.0003 [-0.0061, +0.0044] | -0.0025 [-0.0063, +0.0003] |
| EPE, camera 0 (upstream) | -1.2% [-2.6, -0.0] | +0.7% [-0.1, +1.9] |
| APD, own camera | +0.0009 [-0.0024, +0.0038] | -0.0030 [-0.0063, +0.0000] |
| EPE, own camera | -1.2% [-2.4, +0.1] | +0.8% [-0.2, +2.1] |
| self-frame squared error | -3.4% [-6.6, -0.6] | +0.3% [-0.6, +2.8] |
| self-frame depth error (RMS log ratio) | -2.7% [-5.1, -0.3] | +0.6% [-0.0, +1.7] |
| camera-frame error, total | -0.1% [-13.8, +3.2] | -2.9% [-4.5, -0.0] |
| camera-frame error, rigid gauge part | +3.4% [-9.0, +5.8] | +5.1% [-0.8, +11.1] |
| camera-frame error, non-rigid part (camera swap's target) | -15.2% [-22.8, -6.7] | -7.9% [-9.8, -3.2] |
| camera-swap residual (label-free, grid) | -37.2% [-40.2, -31.7] | -38.4% [-41.9, -35.0] |
| pose error, rotation (Umeyama, grid) | -1.0% [-4.7, +2.0] | -3.0% [-7.1, +0.8] |
| pose error, translation (Umeyama, grid) | -3.5% [-5.1, +19.2] | +22.1% [+7.8, +39.2] |
| 3D error, shared part T (design 1) | -2.2% [-3.1, +0.3] | -1.7% [-5.2, +0.9] |
| 3D error, source part S | -6.1% [-15.7, -0.7] | -5.4% [-15.2, +2.4] |
| 3D error, camera part C | +9.3% [-11.3, +9.9] | -8.9% [-12.8, -0.8] |
| 3D error, total (design 1) | -2.1% [-4.2, -0.9] | -2.1% [-6.3, +0.8] |
| share of 3D error, T (base -> run) | 0.736 -> 0.735 | 0.894 -> 0.898 |
| share of 3D error, S (base -> run) | 0.189 -> 0.182 | 0.104 -> 0.100 |
| share of 3D error, C (base -> run) | 0.073 -> 0.081 | 0.002 -> 0.002 |

TTT diagnostics (mean over clips; label-free except under gt_pose):

| Diagnostic | `po_mini` | `ds_mini` |
| --- | ---: | ---: |
| probe_res_median_before | 0.0031 | 0.0018 |
| probe_res_median_after | 0.0014 | 0.0008 |
| probe_depth_ratio_median | 1.0006 | 0.9993 |
| probe_drift_rel_median | 0.0039 | 0.0027 |
| probe_drift_px_median | 0.3644 | 0.2404 |
| seconds | 45.3759 | 45.1379 |

## cs_lr3e-6_d0.1_s200

Settings: `{"loss": "camera_swap", "steps": 200, "lr": 3e-06, "warmup": 20, "params": "decoder", "pairs": 8, "pixels": 192, "distill_queries": 1024, "lam_cs": 1.0, "lam_distill": 0.1, "psi": "huber", "grad_clip": 1.0, "amp": null, "seed": 0}`

| Measure | `po_mini` | `ds_mini` |
| --- | ---: | ---: |
| clips | 10 | 10 |
| APD, camera 0 (upstream) | -0.0016 [-0.0069, +0.0022] | -0.0014 [-0.0035, +0.0005] |
| EPE, camera 0 (upstream) | +0.1% [-1.6, +1.7] | +0.3% [-0.3, +1.0] |
| APD, own camera | +0.0005 [-0.0019, +0.0043] | -0.0014 [-0.0035, +0.0002] |
| EPE, own camera | -0.5% [-2.5, +0.6] | +0.1% [-0.3, +0.7] |
| self-frame squared error | +0.4% [-1.9, +2.7] | -0.2% [-0.8, +1.2] |
| self-frame depth error (RMS log ratio) | -0.2% [-1.4, +1.5] | +0.3% [-0.5, +1.6] |
| camera-frame error, total | -5.6% [-7.0, -0.8] | -1.9% [-5.4, +1.8] |
| camera-frame error, rigid gauge part | -6.2% [-9.0, +0.7] | -0.2% [-2.6, +3.0] |
| camera-frame error, non-rigid part (camera swap's target) | -3.3% [-9.4, +0.4] | -2.8% [-7.6, +6.0] |
| camera-swap residual (label-free, grid) | -36.6% [-38.9, -33.3] | -37.6% [-41.3, -33.5] |
| pose error, rotation (Umeyama, grid) | -0.1% [-3.5, +2.9] | +0.0% [-1.7, +1.6] |
| pose error, translation (Umeyama, grid) | -7.5% [-9.0, +16.0] | +4.5% [-1.3, +11.8] |
| 3D error, shared part T (design 1) | -6.4% [-11.0, +4.2] | -1.1% [-5.5, +4.4] |
| 3D error, source part S | -2.5% [-11.1, +4.7] | -13.9% [-25.7, -3.5] |
| 3D error, camera part C | -14.7% [-15.0, +0.9] | +11.5% [-10.4, +27.4] |
| 3D error, total (design 1) | -6.3% [-10.6, +3.0] | -2.4% [-7.0, +1.6] |
| share of 3D error, T (base -> run) | 0.736 -> 0.735 | 0.894 -> 0.906 |
| share of 3D error, S (base -> run) | 0.189 -> 0.197 | 0.104 -> 0.091 |
| share of 3D error, C (base -> run) | 0.073 -> 0.066 | 0.002 -> 0.002 |

TTT diagnostics (mean over clips; label-free except under gt_pose):

| Diagnostic | `po_mini` | `ds_mini` |
| --- | ---: | ---: |
| probe_res_median_before | 0.0028 | 0.0017 |
| probe_res_median_after | 0.0013 | 0.0008 |
| probe_depth_ratio_median | 1.0011 | 1.0002 |
| probe_drift_rel_median | 0.0036 | 0.0026 |
| probe_drift_px_median | 0.3126 | 0.2593 |
| seconds | 90.2482 | 89.9353 |

