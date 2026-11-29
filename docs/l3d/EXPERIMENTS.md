# L3D Part A: initial experiments (contract)

Shared contract for everyone (people and agents) writing Part A code. The project
plan is `docs/l3d/proposal_main.tex` (local only, not committed: the repo is
public). Meeting notes live in the team Google Doc.

Branch: `alicia/part-a-initial`. Do not commit or push without Alicia's OK.
Python env: `.venv/` at the repo root (CPU torch 2.6.0 with MPS, numpy 2.2.5,
scipy, pytest, modal, huggingface_hub, gdown). Run tests with
`.venv/bin/python -m pytest tests/l3d -q`.

## 1. What "initial experiments" means (this week)

| ID | What | Needs | Owner file(s) |
| --- | --- | --- | --- |
| G0 | Reproduce README WorldTrack numbers for `OpenD4RT_48CLIP_9Mix_NoCropAUG` (Gate 0: within ±2 APD per subset) | GPU, 14 GB ckpt, WorldTrack data | upstream `eval_track3d_in_worldtrack.py` (unchanged); result `results/l3d/gate0/` |
| Q | Decode arbitrary queries `(u, v, t_s, t_t, t_c)` against one cached encoder pass, not only whole tracks | GPU for real runs; CPU for tests | `l3d/engine.py`, `l3d/worldtrack_clip.py` |
| DUMP | Write decoded-query tables (schema in section 3) for the query designs in section 4 (design 5 in a second decode pass) | GPU | `scripts/l3d/dump_queries.py` |
| A2 | Sensitivity test of the five checks on a synthetic scene with injected errors (Table 1 of the proposal confirmed or corrected) | CPU only | `l3d/sensitivity.py`, `scripts/l3d/run_sensitivity_synthetic.py` |
| A1 | GT error decomposition: image-plane, depth offset/jitter, camera-frame (Sim(3) gauge + non-rigid) | CPU, on dumped tables | `l3d/decompose.py`, `scripts/l3d/run_a1_decompose.py` |
| A3 | T/S/C split (two-way ANOVA over source x camera frames), S share vs `abs(t_s - t_t)`; Spearman, AUROC, risk-coverage per check vs native confidence | CPU, on dumped tables | `l3d/tsc.py`, `l3d/detection.py`, `l3d/check_rows.py`, `scripts/l3d/run_a3_tsc.py`, `scripts/l3d/run_a3_detection.py` |
| A4 | Pose baselines: Umeyama, confidence-weighted Umeyama, ray center (adt_mini, po_mini, ds_mini have GT poses; pstudio_mini is a fixed camera) | CPU, on dumped tables | `l3d/checks.py`, `l3d/geometry.py`, `l3d/check_rows.py`, `scripts/l3d/run_a4_pose.py` |
| B | WorldTrack baselines: OpenD4RT vs ARROW vs TrackEverything on the same queries, under the Gate 0 rule and ARROW's in-image rule | GPU (each model in its own env); scoring on CPU with WorldTrack data | `scripts/l3d/run_opend4rt_worldtrack_preds.py`, `run_arrow_worldtrack_ourqueries.py`, `run_trackeverything_worldtrack.py`, `score_worldtrack_preds.py`, `run_baselines_table.py`; result `results/l3d/baselines/` |
| B0 | Part B baselines B0 / B0-C: test-time ensembling over k source frames (model or GT `u2`) and over k camera frames (mapped by `T*` or GT pose), k = 2, 4, 6 from the existing dump | CPU, on dumped tables (k = 8 needs a new dump) | `l3d/ensemble.py`, `scripts/l3d/run_b0.py`; result `results/l3d/b0/` |
| T0 | Part B T0: training-free optimization of the outputs with each loss check (source swap, camera swap, ray center) plus a proximity term, against B0 / B0-C at matched k (Gate 2); B0 estimator and partner-set ablations | CPU, on dumped tables | `l3d/t0.py`, `scripts/l3d/run_t0.py`; result `results/l3d/t0/` |
| A3c | RQ2: each check residual combined with the native confidence (rank average, cross-validated logistic), partial Spearman given confidence | CPU, on dumped tables | `scripts/l3d/run_a3_combined.py`; result `results/l3d/a3_combined/` |
| A4r | RQ3's pose prediction at test time: `T*` refitted with outlier rejection (trim, IRLS, exp(conf) weights) vs an oracle trim by GT error | CPU, on dumped tables | `l3d/pose_robust.py`, `scripts/l3d/run_a4_robust.py`; result `results/l3d/a4_robust/` |
| TTT | RQ3 with the check as a loss: per-clip test-time fine-tuning of the decoder with camera swap (the check that passed Gate 1), and a GT-pose oracle (section 6) | GPU | `l3d/ttt.py`, `scripts/l3d/dump_queries.py --ttt-*`, `scripts/l3d/run_ttt.sh`, `scripts/l3d/run_ttt_compare.py`, `scripts/l3d/ttt_per_clip.py`; result `results/l3d/ttt/` (dev: `results/l3d/ttt_dev/`) |
| FOV | Field of view: focal lengths implied by the outputs (label-free fit); a square-pixel correction (label-free) and a GT-focal oracle, scored with the TTT measures (section 7) | CPU, on dumped tables | `scripts/l3d/run_focal_fix.py`; result `results/l3d/focal_fix/` |
| B0u | B0 at k = 2 split by correspondence error, and a label-free 2D-agreement filter (section 7) | CPU, on dumped tables | `scripts/l3d/run_b0_u2err.py`; result `results/l3d/b0_u2err/` |
| A3w | A3 detection within each clip vs pooled over clips (section 7) | CPU, on dumped tables | `scripts/l3d/run_detection_within_clip.py`; result `results/l3d/detection_within_clip/` |

## 2. Conventions

- **Clip.** A clip is `T <= 48` consecutive frames of one WorldTrack sequence
  (default: frames `[0, 48)`), resized to the model's 256x256, with the
  aspect-ratio token `W_native / H_native`. One encoder pass per clip; every
  query of that clip is decoded against the same cached memory, so `t_s`,
  `t_t`, `t_c` are clip-local indices in `[0, T)`. (Upstream eval on 64 frames
  uses `anchor_clip` re-encoding; that is only for G0.)
- **Pixels.** Normalized like upstream eval: `u = x_px / (W_native - 1)`,
  `v = y_px / (H_native - 1)`, in `[0, 1]`. The model's `uv_2d` head uses the
  same normalization. `K_gt` is in native pixels (`fx_fy_cx_cy` from the npz).
- **Cameras.** Right-handed, `+x` right, `+y` down, `+z` forward. WorldTrack
  `tracks_XYZ[t, n]` is track `n` at frame `t` in camera `t`'s own coordinates.
  `extrinsics_w2c[t]` is re-based so world = camera of clip frame 0 (as in
  `load_worldtrack_sequence`); if absent (Panoptic Studio, fixed camera) use
  identity. GT point of track `n` at time `t` in camera `c`:
  `X_c = T_w2c[c] @ inv(T_w2c[t]) @ X_t(n)`.
- **Model outputs.** `xyz_3d` is the point at time `t_t` in camera `t_c`'s
  coordinates, up to one unknown global scale. `visibility` and `confidence`
  are logits; use `sigmoid` (the loss uses `sigmoid(confidence)`).
- **Scale.** One global median-norm scale per clip,
  `s = median(|X_gt|) / median(|P_hat|)` over all finite self-frame
  (`t_c == t_t`) outputs with GT, exactly like
  `_compute_scale_factor_global` in `eval_track3d_in_worldtrack.py`, excluding
  design 5 (its source pixel is the model's, not GT; `l3d.decompose.table_scale`).
  Report `s`.
- **Depth-normalized residuals.** Any 3D residual used as a check is divided by
  the mean depth (z) of the points involved, so shrinking the scene cannot lower it.
- **Median depth.** A clip's reference depth (the `is_static` cut; the motion-group cut
  `0.02 * median depth` of A1 and GAUGE, `l3d.decompose.table_groups`; the translation
  normaliser of A4 (with ATE / RPE), A4r and the TTT comparison) is the median of the
  finite GT `z > 0` in `gt_xyz_cam` (`l3d.decompose.reference_depth`). Not the signed
  median: out-of-view entries can be behind the camera, and on 4 of the 200 baseline clips
  most of them are. A4r had its own copy of the signed median; it was fixed and rerun on
  2026-11-27. Its median translation errors move by up to 13%, its ratios to Umeyama by at
  most 0.008, and the share of pairs that beat Umeyama by at most 0.02. The ratios move
  because pairs from clips with a negative normaliser used to be clipped to a ratio of 1.
  No conclusion changes.

## 3. Decoded-query table (`.npz`, one file per clip)

Written by `scripts/l3d/dump_queries.py`, read by every analysis module.
Path: `<results_root>/<run_name>/<subset>/<sequence>__c<clip_start>.npz`.
Arrays not listed as optional are required. `M` queries, `N` tracks, `T` frames.

| Key | Shape / dtype | Meaning |
| --- | --- | --- |
| `subset`, `sequence` | str (0-d) | e.g. `po_mini`, `cnb_dlab_0215_3rd` |
| `clip_start`, `T` | int (0-d) | clip = native frames `[clip_start, clip_start + T)` |
| `hw_native` | `[2]` int | `(H, W)` of the native frames |
| `K_gt` | `[3, 3]` f64 | native-pixel intrinsics |
| `T_w2c_gt` | `[T, 4, 4]` f64 | world = clip frame 0 |
| `has_pose_gt` | bool (0-d) | False when the npz has no `extrinsics_w2c` |
| `gt_xyz_cam` | `[T, N, 3]` f32 | tracks in own-camera coords (NaN invalid) |
| `gt_uv` | `[T, N, 2]` f32 | normalized GT pixels |
| `gt_vis` | `[T, N]` bool | GT visibility |
| `is_static` | `[N]` bool | GT world displacement over the clip `< 0.01 * median depth` |
| `design` | `[M]` int8 | query design id (section 4) |
| `q_track` | `[M]` int32 | track index, or `-1` for a grid pixel with no GT track |
| `q_parent` | `[M]` int32 | design 5: row (in this table) of the design-4 query whose `p_uv` is this row's source pixel; `-1` for every other design |
| `q_u`, `q_v` | `[M]` f32 | source pixel (normalized) |
| `q_ts`, `q_tt`, `q_tc` | `[M]` int16 | source, target, camera frame |
| `p_xyz` | `[M, 3]` f32 | predicted point (model scale, camera `q_tc`) |
| `p_uv` | `[M, 2]` f32 | predicted 2D position at `q_tt` (normalized) |
| `p_vis_logit`, `p_conf_logit` | `[M]` f32 | raw logits |
| `g_xyz` | `[M, 3]` f32 | GT point at `q_tt` in camera `q_tc` (NaN if `q_track == -1`) |
| `g_uv` | `[M, 2]` f32 | GT pixel at `q_tt` (NaN if no track) |
| `g_vis` | `[M]` bool | GT visibility at `q_tt` |
| `model_ckpt`, `model_config` | str (0-d) | provenance |
| `memory_path` | str (0-d), optional | cached encoder memory (`.pt`, fp16) if saved |

## 4. Query designs

| id | Name | Queries | Used by |
| --- | --- | --- | --- |
| 0 | `track` | frame-0-visible tracks (all of them), `t_s = 0`, every `t_t`, `t_c in {t_t, 0}` | sanity vs upstream eval inside one clip; A1 |
| 1 | `cross` | up to 256 tracks; 8 target frames evenly spaced; for each `(n, t_t)`, 6 source frames where `n` is GT-visible (always include `t_t` if visible), GT source pixel; 6 camera frames always including `t_t` and 0; full crossed grid `S x C` | A3 T/S/C split; source-swap and camera-swap residuals; A1 camera-frame error |
| 2 | `grid` | 32x32 pixel grid of frame `t` (`t_s = t_t = t`), decoded in `t_c = t` and in `t_c = c` for `c in {0, t-4, t+4}` (clipped to `[0, T)`), for every `t` | camera swap, ray center, pose baselines (A4), intrinsics fit |
| 3 | `static` | GT-static tracks (up to 256), `t_s` = first visible frame, every `t_t`, `t_c in {0, T // 2}` | static rigidity |
| 4 | `selfmatch` | for each design-1 group `(n, t_t)`: anchor `t1` = `t_t` if it is a source, else the nearest source (earlier on ties); `t_s = t1` with GT pixel, `t_t = t_c = t2` for the group's sources, so `p_uv` gives the model's own `u2 = uv_hat(u1, t1, t2, t2)`; duplicate `(n, t1, t2)` rows dropped | parents of design 5 |
| 5 | `swap` | second decode pass: for each design-1 group `(n, t3)` with anchor `t1`, every source `t2 != t1` and every group camera `c`: `t_s = t2`, `t_t = t3`, `t_c = c`, source pixel = the parent design-4 `p_uv` of `(n, t1, t2)` clipped to `[0, 1]` (`q_parent`); rows whose parent `p_uv` is non-finite are dropped. `g_xyz` is track `n`'s GT, as if `u2` were right | source swap with model correspondences: `|P_5 - P_1(n, t1, t3, c)|` vs the GT-`u2` control `|P_1(n, t2, t3, c) - P_1(n, t1, t3, c)|`; `l3d.table.source_swap_rows` returns the row triples |

## 5. Results layout

- Small, committable summaries: `results/l3d/<experiment>/` (`.json`, `.md`, `.png`). Gate 1 combines them:
  `scripts/l3d/run_gate1.py` -> `results/l3d/gate1/`. Gate 3's self-correspondence error (design 4):
  `scripts/l3d/run_gate3_selfcorr.py` -> `results/l3d/gate3_selfcorr/`. Risk-coverage figure:
  `results/l3d/a3_detection/risk_coverage.png` (`run_a3_detection.py --from-json` redraws it).
- T/S/C figure: `results/l3d/a3_tsc/a3_tsc.png` (`run_a3_tsc.py --from-json`). GAUGE baseline (GT anchors, a
  reference): `l3d/gauge.py`, `scripts/l3d/run_gauge.py` -> `results/l3d/gauge/`. Bootstrap 95% CIs of the gate
  numbers over clips: `scripts/l3d/run_bootstrap.py` -> `results/l3d/bootstrap/` (run after the other results).
- Splits by GT visibility (at `t_t`), motion (`is_static`) and parallax (angle at the GT point between cameras
  `t_s` and `t_t`; bins 0-1, 1-5, >= 5 degrees): `l3d/splits.py`, `scripts/l3d/run_splits.py` -> `results/l3d/splits/`
  (tracking APD/EPE, self-frame depth share and T/S/C shares per bin).
- B0 / B0-C (`l3d/ensemble.py`, `scripts/l3d/run_b0.py` -> `results/l3d/b0/`): each ensemble averages the query's
  output with `k - 1` of the dump's other source (design 5 / design 1) or camera (design 1) outputs, averaged over
  every subset of them, and is compared with the single output on the same cells; B0-C references camera `t_t`
  (self-frame) or camera 0 (world). Confidence weighting uses `exp(logit)`: the released model's
  `sigmoid(confidence)` is 0.9998-1 everywhere (logits 7.5-12).
- T0 (`l3d/t0.py`, `scripts/l3d/run_t0.py` -> `results/l3d/t0/`): on the B0 / B0-C cells, minimizes
  `sum_j rho(|a - b_j| / z) + lam/2 (|a - a0|^2 + sum_j |b_j - b0_j|^2) / z^2` with `u2` and `T*` fixed (closed form per
  cell; IRLS for Huber / Cauchy), plus the ray-center variant on camera-0 outputs; the penalty and `lam` are chosen by
  2-fold CV over clips. Per-clip sums are cached in `output/l3d/t0/per_clip.pkl` (`--from-cache` re-renders).
- Report headers name the model from the dump manifest's `run_name` (`l3d.report.model_label`); every runner takes
  `--model-label` to override it (e.g. for another model's dump).
- WorldTrack baselines: each model saves `<subset>/<seq>.npz` (`pred_tracks_ref0`, `query_uv`) under
  `output/l3d/baselines/<model>/`; `score_worldtrack_preds.py` scores them with the upstream Gate 0 metric code
  (`--in-image` for ARROW's query rule, `--self-test` for a GT sanity check), and `run_baselines_table.py`
  -> `results/l3d/baselines/`. Save `query_uv` as float64: a few ds queries project to |u| ~ 1e6 px, where float32
  rounding fails the scorer's 1e-2 px match check.
- GT poses: `po_mini` extrinsics are off from orthonormal by up to ~1e-3, so every analysis projects rotations
  to SO(3) (`l3d.geometry.rigidify`, used by `relative_pose`).
- Large artifacts (decoded tables, cached memory, logs) stay off git:
  `output/l3d/...` locally, or the remote volume/bucket.

## 6. Test-time fine-tuning (TTT)

Scope: the smallest experiment that uses a check as a loss (RQ3). The proposal's E1-E5 train on PointOdyssey and
Dynamic Replica; TTT adapts the decoder on each test clip instead, with no labels and no training data, so it tests
the same question: does using the check as a loss reduce the error component it sees, and does that reach the total?

- **Per clip** (`l3d/ttt.py`, `dump_queries.py --ttt-loss ...`): encode once (frozen encoder, cached memory). Then run
  `steps` Adam steps on the decoder-side weights (`decoder`: query embedder + decoder + heads; `norm`: the decoder's
  LayerNorm affine parameters only). Decode the designs with the adapted weights, then restore the released weights
  exactly before the next clip. Dropout is off. Training and decoding are fp32, like the baseline dump. Adam uses a
  linear learning-rate warmup over 20 steps.
- **Loss** `L = lam_cs * L_cs + lam_distill * L_distill`, on fresh random queries (never the design queries):
  - `L_cs` is the camera swap of section 2 / `l3d.checks.camera_swap`. Per step, 8 pairs `(t, c)` (`c != t`, uniform)
    with 192 uniform random pixels of frame `t`, decoded in camera `t` and in camera `c`. `T*` is the SE(3) Umeyama fit
    of the detached outputs, held fixed (no gradient). The residual is `r = |T* P_t - P_c| / zbar` (`zbar` detached),
    under a Huber penalty with scale `delta` = the unadapted model's median `r` on the clip's schedule (label-free),
    divided by `delta^2`.
  - `L_distill`: every output of the step (the pair queries plus 1024 random queries with `t_c` in {`t_t`, 0, uniform})
    stays near the unadapted model's. The 3D term is `(|P - P0| / |z0| / delta)^2` and the 2D term is the uv drift in
    pixels of the 256x256 input, squared. This is the collapse control: the teacher is the released model, decoded
    once over the whole schedule before training.
  - **Oracle** `--ttt-loss gt_pose`, which is NOT label-free: `T*` is replaced by the GT relative pose, with its
    translation divided by the clip's GT scale (the upstream median scale of the unadapted self-frame outputs at GT
    pixels). It can see the rigid gauge that the label-free fit absorbs (section 4 of the proposal; A1: 73-98% of the
    camera-frame error on adt / po / pstudio).
  - A probe batch from the same schedule is never trained on. It records the label-free residual before and after,
    the median depth ratio to the teacher (collapse monitor) and the drift (manifest `ttt_probe_*`).
- **Clips and split**: adt, po and ds (GT poses; pstudio has a fixed camera), clip `[0, 48)`, designs 0-2, the same
  seed as the baseline dump, so the queries match. `--split dev` keeps every 5th sequence by sorted name (10 per
  subset), and `--split test` keeps the other 40. Settings are chosen on dev only; results are reported on test.
- **Settings probe** (2026-11-24; two dev clips, `po_mini/cab_e_3rd_1` and `ds_mini/01f258-3_obj_source_left_6`, so
  no test clip is involved). The first plan was bf16 training at lr 1e-5 to 1e-4; at lr 3e-5 it lowered that po
  clip's camera-0 APD from 0.786 to 0.730.
  - **bf16** starts at 2-3x the camera-swap loss of fp32, because bf16 rounding (~0.4% relative) is larger than the
    residual (~0.12% of depth). Training is therefore fp32.
  - **fp32 at lr 1e-5** still overshoots: the loss spikes for about 20 steps, and APD drops by 0.004-0.015.
  - **lr 3e-6 with `lam_distill` 0.1** cuts the probe residual by about 40% on both clips, with EPE -1.5% (po) and
    -2.5% (ds).
  - **`norm` at lr 1e-4** barely moves.
  - These results set the dev grid below and the 20-step warmup.
- **Dev sweep** (`scripts/l3d/run_ttt.sh`, po + ds dev, `decoder`, 100 steps unless noted):
  - `zero`: 0 steps, which must reproduce the baseline.
  - lr 3e-6 with `lam_distill` 0.1.
  - lr 1e-6 with `lam_distill` 0.1.
  - lr 3e-6 with `lam_distill` 0.03.
  - lr 3e-6 with `lam_distill` 0.1, at 200 steps.
- **Selection rule** (fixed before the dev sweep): the camera-swap config with the largest pooled reduction of the
  non-rigid camera-frame error (camera swap's target) on po + ds dev, among the configs whose dev camera-0 APD drops
  by at most 0.005 on every subset. That config and the `gt_pose` oracle with the same settings then run on test
  (adt, po, ds).
- **Dev result** (2026-11-26, `results/l3d/ttt_dev/ttt.md`; 10 po + 10 ds dev clips):
  - `zero` reproduces the baseline exactly on every measure.
  - Pooled po + ds change of the non-rigid camera-frame error, with 95% CIs over clips:

    | Config | Non-rigid error | Worst APD change |
    | --- | ---: | ---: |
    | lr 3e-6, `lam_distill` 0.1 | -9.3% [-14.9, -2.1] | -0.003 (ds) |
    | lr 1e-6, `lam_distill` 0.1 | -9.1% [-12.2, -5.9] | -0.001 (po) |
    | lr 3e-6, `lam_distill` 0.03 | **-13.8% [-19.8, -6.7]** | -0.003 (ds) |
    | lr 3e-6, `lam_distill` 0.1, 200 steps | -3.2% [-8.4, +0.2] | -0.002 (po) |

  - Every config is within the APD limit, so the rule selects **lr 3e-6, `lam_distill` 0.03, 100 steps**. The test
    runs are `cs_lr3e-6_d0.03` and `gt_lr3e-6_d0.03`.
  - Dev observations (not the test result):
    - The label-free camera-swap residual drops by 28-38% in every config, but the non-rigid error drops by only
      3-15%. At 200 steps the residual drops as much as at 100 (-37%), but the non-rigid error drops much less, so
      the check and its target come apart as training goes on.
    - The selected config raises the ds Umeyama translation error by 22% [+8, +39] and the ds gauge by 5% [-1, +11].
- **Comparison** (`scripts/l3d/run_ttt_compare.py`): paired per clip against the baseline dump, with 95% CIs from
  resampling clips. Both tables are cut to designs 0-2 first. (The baseline dump also has designs 3-5. The first dev
  comparison left them in, which shifted the clip scale and the self-frame pool by up to 1.4% per clip on ds.) The
  measures are:
  - upstream APD / EPE in camera 0 and in each frame's own camera;
  - A1 self-frame error, and the camera-frame error split into gauge and non-rigid parts;
  - A4 Umeyama pose error and the camera-swap residual;
  - the A3 T / S / C parts of the design-1 3D error.

  `--from-json <ttt.json> --cache <pickle>` re-renders a result from the per-clip cache, without the dumps.
- **Reference-depth fix** (2026-11-27): the test and dev tables were regenerated after the positive median depth
  (section 2). Only pose translation changes. Its normaliser is GT-only, so each clip's base and run values scale
  by the same factor, and per-clip ratios and medians stay the same. The exception is the 2 po test clips whose old
  normaliser was negative: they were left out of the medians before and are now counted. The run dumps stay on the
  GPU box, so the cached values were rescaled. A recompute of all 120 test and 20 dev baseline clips with the
  merged code matched the rescaled values to 1e-12, and every other measure to 1e-9. Pooled translation change,
  before -> after:

  | Run | adt | po | ds |
  | --- | --- | --- | --- |
  | camera swap | -2.6% -> -3.1% | +5.2% [-2.9, +20.6] -> +7.6% [+2.6, +13.6] | +23.9% -> +24.0% |
  | GT-pose oracle | -44.4% -> -44.5% | -59.3% -> -65.0% | -67.8% -> -67.8% |

  On dev, po moves up by 6-13 points per config (for example `lr 3e-6, lam_distill 0.03`: -3.5% -> +8.8%), and ds
  does not change. The selection rule does not use pose, so the selected config is the same.
- **Prediction (RQ3)**: label-free TTT lowers the camera-swap residual and the non-rigid camera-frame error on po and
  ds. It leaves the gauge, the pose error and the shared T part about unchanged, so the total error and APD barely
  move; on adt, whose camera-frame error is 98% gauge, nothing changes. The oracle lowers the gauge and the pose
  error, which shows that the limit is what the check can see, not the optimization.
- **Test result** (2026-11-27; 40 test clips each of adt, po and ds; `results/l3d/ttt/ttt.md` pooled with CIs,
  `results/l3d/ttt/per_clip.md` per clip):
  - The table gives the median per-clip change (APD: difference; errors: relative), with the share of clips that
    got better in brackets:

    | Measure | Camera swap (label-free): adt / po / ds | GT-pose oracle: adt / po / ds |
    | --- | --- | --- |
    | camera-swap residual | -46% / -40% / -36% (100% / 100% / 100%) | -32% / -31% / -35% (95% / 92% / 100%) |
    | camera-frame, non-rigid | -34% / -14% / -10% (98% / 85% / 72%) | -31% / -15% / -14% (92% / 80% / 88%) |
    | camera-frame, gauge | +2% / +2% / +2% (32% / 35% / 40%) | -70% / -66% / -69% (98% / 100% / 100%) |
    | pose error, rotation | +3% / +2% / -1% (40% / 42% / 52%) | -57% / -63% / -73% (100% / 100% / 100%) |
    | pose error, translation | +6% / +10% / +20% (35% / 20% / 12%) | -65% / -64% / -67% (98% / 100% / 100%) |
    | 3D error, C part | +8% / -1% / -14% (38% / 52% / 78%) | -85% / -80% / -68% (95% / 100% / 100%) |
    | 3D error, T part | -0.4% / +0.2% / -0.4% | +1.2% / -0.7% / -0.6% |
    | 3D error, total (design 1) | +0.1% / +0.1% / -0.6% | -1.6% / -3.1% / -1.0% (68% / 72% / 72%) |
    | APD, camera 0 | -0.0002 / +0.0005 / -0.0010 | +0.0003 / +0.0009 / -0.0003 |

  - **Label-free camera swap** does what the check can see, on all three subsets: the residual drops on every
    clip, and the non-rigid error drops on most clips. It cannot see the gauge, and the gauge and the implied pose get
    slightly worse: translation error rises on 65-88% of clips, and the pooled rise is +8% [+3, +14] on po and
    +24% [+16, +33] on ds. Tracking does not move: pooled camera-0 APD is +0.0006 / +0.0009 / -0.0004, with every
    CI including 0.
  - **The GT-pose oracle** removes about two-thirds of the gauge and the pose error, and 68-85% of the C part, on
    nearly every clip. Even so, the median clip's 3D error drops by only 1-3%, and its camera-0 APD by less than
    0.001, because the shared T part is 84-94% of the 3D error (A3). The pooled camera-0 APD gain is +0.022
    [+0.005, +0.046] on adt and +0.006 [+0.002, +0.012] on po, with none on ds. It comes from a minority of clips:
    8 of 39 on adt and 10 of 40 on po gain more than 0.01. Those are the clips with the largest baseline gauge
    (Spearman of gain vs baseline gauge RMS: +0.49 on adt, p = 0.001; +0.38 on po, p = 0.02; -0.12 on ds).
    One adt clip (`decoration_skeleton_seq139_8`) has no finite camera-0 APD and is left out of the APD numbers.
  - **Against the prediction**:
    - The camera-swap residual, non-rigid error, T part and APD behave as predicted, and so does the oracle's gauge
      and pose.
    - The label-free gauge and pose were predicted to stay about unchanged. Instead they get worse, most clearly in
      translation.
    - On adt the non-rigid part also drops, but it is about 2% of the camera-frame error there, so the total does
      not change.
  - **Caveats**:
    - On adt, two test clips (`Apartment_release_decoration_seq131_5`, `_seq138_8`) dominate every pooled
      camera-frame number (one clip has 50-99% of the pooled change). On those clips the model puts up to 36% of the
      self-frame queries behind the camera, so some `(t, c)` pairs have a mean mapped depth near 0. A1 divides by that
      depth, which gives RMS values around 1e11. The medians above are not affected. The A1 gauge share itself is
      robust to this: adt is 0.979 as published, 0.980 without pairs whose mean depth is below 0.1x the clip depth,
      and 0.981 when dividing by mean distance instead of depth. The per-clip median gauge share is lower (adt 0.90,
      po 0.58, ds 0.43) than the pooled one.
    - One setting, 100 steps, and one clip window. Selection used the dev non-rigid error only.

## 7. Follow-up analyses (2026-11-28)

Three CPU analyses on the baseline dump (all 200 clips, clip `[0, 48)`). Each tests one open question in the results
above.

- **Field of view** (`results/l3d/focal_fix/focal_fix.md`). Is part of the error that every query of a point shares
  (T, 84-94% of the 3D error, A3) a wrong camera?
  - Fitted per clip from the model's own self-frame grid outputs (`l3d.check_rows.fit_K`, label-free), adt's vertical
    focal length is 18% too long (fy fit / fy GT median 1.178) while fx is about right (0.970). So fy / fx = 1.20
    [p10 1.10, p90 1.38], against 0.99-1.01 on po, pstudio and ds.
  - Every subset has square pixels, so fy / fx is a label-free flag. With |fy / fx - 1| > 5% it fires on 98% of adt
    clips and on 0-2% of the others. Jaehoon's gallery saw the same (`results/l3d_compare/focal_t0.md` on
    `jc/stage1-plan`). adt is the only subset with square frames (512 x 512; the others are 16:9). The upstream
    native-aspect fix `855894b` is in our code.
  - Outputs decoded in camera 0 carry the same squash as self-frame outputs (a GT check on design 0, in the report), so
    one factor per clip applies to every output.
  - **Square-pixel correction** (label-free: `y *= fy_fit / fx_fit` on every output, before the clip scale):
    - On adt, camera-0 APD rises by +0.047 [+0.030, +0.068] (mean over clips; median clip +0.016, better on 90% of
      clips) and EPE drops 15.5%. The T part drops 10% on the median clip (lower on 74% of clips).
    - On the other three subsets, APD moves by at most 0.003.
    - For comparison, the label-free TTT changed pooled adt APD by +0.0006 and the GT-pose oracle by +0.022 (section 6,
      40 test clips).
  - The correction *raises* adt's camera-swap residual (+19% on the median clip, lower on only 6% of clips) and the
    non-rigid camera-frame error (+34%, median clip). The model's cameras are rigidly consistent with each other inside
    the squashed space, so undoing the squash makes them less so. That is why camera swap cannot see this error, and a
    camera-swap loss would push against the fix.
  - Pooled numbers are heavy-tailed here: pooled C rises 89% on adt, but one clip (`golden_skeleton_seq100_4`) holds
    98% of that change, and C drops 3% on the median clip. The report has both views.
  - **GT-focal oracle** (x and y rescaled so the outputs imply the GT focal lengths; not label-free): camera-0 APD
    +0.078 / +0.055 / +0.050 / +0.000 (adt / po / pstudio / ds; median clip +0.032 / +0.031 / +0.020). The T part drops
    20% / 2.5% / 13.5% / 0% on the median clip. So a wrong field of view is a sizable part of the shared error on three
    subsets, but only adt's part (anisotropic) is visible to a label-free check. On po and pstudio, fx and fy are off
    together.
- **B0 by correspondence error** (`results/l3d/b0_u2err/b0_u2err.md`, k = 2). Is source ensembling held back by the
  model's 2D correspondences (Gate 3)?
  - No: pairs whose `u2` is within 0.5 px of GT (256-px input) gain -1.3% to 0.0%. The GT-`u2` partner itself gains only
    -0.9% to +1.8% over all pairs.
  - Harm starts at 1-2 px, where the median correspondence is (1.0-2.4 px): -1.5% (adt) to -15% (po). It reaches -17%
    to -46% at 4-8 px, and dynamic points are hit hardest.
  - A label-free filter on how well the two outputs' 2D positions agree never makes B0 helpful. The best is -0.1% to
    -0.6%, keeping 6-25% of the partners.
  - So a better tracker would not rescue B0. Its ceiling is the GT-`u2` control (at most +2%), because S is small and
    the rest of the error is shared. Gate 3's 2 px rule is too loose for averaging.
- **Detection within each clip** (`results/l3d/detection_within_clip/detection_within_clip.md`). Do the A3 AUROCs,
  pooled over clips, rank points or only clips?
  - Source swap (model `u2`): within-clip AUROC 0.69 / 0.75 / 0.71 / 0.73 (adt / po / pstudio / ds), against pooled
    0.81 / 0.76 / 0.72 / 0.72. It beats the confidence inside 78-90% of clips (confidence within clip: 0.57 / 0.58 /
    0.57 / 0.66), so the claim holds at the point level.
  - adt's pooled AUROCs are mostly clip ranking. 42-49% of its pooled positives sit in 5 of its 50 clips. Scoring each
    row by its clip's median residual alone gives 0.77 (source swap) and 0.84 (camera swap). Within clips, camera swap
    drops from 0.83 to 0.66.
  - Camera swap within clips: 0.66 / 0.63 / 0.62 / 0.64, beating the confidence in 54-76% of clips. On ds it ties with
    the confidence (0.638 vs 0.636).
  - Ray center is worse than the confidence within clips on every subset (0.50-0.63 vs 0.65-0.68). Its pooled lead on
    adt (0.71 vs 0.63) was clip ranking.
  - The confidence is scored in float64 here (A3's float32 sigmoid tied 97-99% of rows), so its numbers differ slightly
    from `a3_detection.md`.
