# Frame study: do 4D models beat 3D models on one frame?

Design-6 queries (every frame t, up to 512 GT-visible tracks at their GT pixel, `t_s = t_t = t`, `t_c in {t, 0}`)
answered by five models on the same WorldTrack clips, clip `[0, 48)`, seed 0. `frame_eval.md` has every table;
`frame_eval.json` has the per-clip values. Metrics: `l3d/frame_eval.py`; report: `scripts/l3d/run_frame_eval.py`.

| Model | Type | Weights | Input |
| --- | --- | --- | --- |
| MoGe-2 | 3D, one image | `Ruicheng/moge-2-vitl`, code `74fbce0` | native size, one frame at a time |
| Pi3 | 3D, multi-view | `yyfz233/Pi3`, code `a65e87e` | 48 frames, at most 255k px |
| VGGT | 3D, multi-view | `facebook/VGGT-1B`, code `a288dd0` | 48 frames, longest side 518 |
| flow3r | 4D (fine-tuned from Pi3) | `Clara211111/flow3r`, code `6366c77` | 48 frames, at most 255k px |
| OpenD4RT | 4D | `OpenD4RT_48CLIP_9Mix_NoCropAUG` | 48 frames, 256 x 256 |

- Clips: `adt_mini` 50, `ds_mini` 50, `po_mini` 50, `pstudio_mini` 40 of 50. Google Drive blocked the download of
  10 `pstudio_mini` and all 8 `tum` files; they are not in this run.
- Run: 1x L40S (AWS g6e.xlarge, Spot), Nov 20-21 2026, code `bd00b34` + the median table in `run_frame_eval.py`.
  The dump ran in three batches as the data arrived; `scripts/l3d/merge_dumps.py` merged them per model.
- Not run yet: the 1/8-frame context runs for Pi3 and VGGT (`CONTEXT=1`, hypothesis H3).

## Read these numbers with care

1. **Training overlap.** Use only the subsets held out for both models of a comparison: Panoptic Studio is held
   out for all five; ADT for all but VGGT (Pi3 and flow3r saw it only through VGGT's initial weights); Dynamic
   Replica is in OpenD4RT's training data; PointOdyssey is in VGGT's, flow3r's and OpenD4RT's.
2. **Means over clips are heavy-tailed on ADT.** A few clips have static-point errors of 9-36 x median depth for
   every model, so the ADT means (the pre-registered primary metric) are driven by 2-3 clips. The median-over-clips
   table shows the robust picture; on ADT it ranks Pi3 (0.033) and flow3r (0.037) far ahead of MoGe-2 (0.077),
   VGGT (0.097) and OpenD4RT (0.121) on static points.
3. **OpenD4RT sees 256 x 256 frames**, the others about 500 px. Errors are measured at the same normalized GT
   pixels, but OpenD4RT has less image detail.
4. **MoGe-2 has no poses**, so it has no world-consistency number.
