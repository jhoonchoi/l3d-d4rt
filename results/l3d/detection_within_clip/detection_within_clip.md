# A3 detection within each clip (OpenD4RT 48CLIP, clip [0, 48))

`scripts/l3d/run_detection_within_clip.py --workers 3` (594 s; code `scripts/l3d/run_detection_within_clip.py`). Same rows and residuals as
`results/l3d/a3_detection/`; error `|s P - X| / |X|`; AUROC for the top 20% of errors. *Pooled*: positives over the
subset's pooled rows (the A3 number). *Clip only*: each row scored by its clip's median score. *Rank within clip*:
each row scored by its percentile inside its clip (pooled positives). *Within clip*: positives = each clip's own
top 20%, mean AUROC over clips [95% CI]. Confidence = `-sigmoid(conf)` in float64.

## source swap, model u2 (design 5 vs 1)

| Subset | Rows | Score | Pooled | Clip only | Rank within clip | Within clip, mean [95% CI] | Within, median | Clips with within > 0.6 |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |
| `adt_mini` | 3014160 | check | 0.805 | 0.768 | 0.628 | 0.685 [0.655, 0.717] | 0.665 | 82% |
| `adt_mini` |  | confidence | 0.542 | 0.539 | 0.532 | 0.567 [0.536, 0.597] | 0.561 | 36% |
| `po_mini` | 3068544 | check | 0.755 | 0.558 | 0.746 | 0.750 [0.725, 0.777] | 0.753 | 94% |
| `po_mini` |  | confidence | 0.581 | 0.529 | 0.589 | 0.584 [0.560, 0.609] | 0.566 | 38% |
| `pstudio_mini` | 2550672 | check | 0.718 | 0.645 | 0.680 | 0.713 [0.687, 0.743] | 0.702 | 86% |
| `pstudio_mini` |  | confidence | 0.590 | 0.648 | 0.541 | 0.565 [0.532, 0.594] | 0.578 | 40% |
| `ds_mini` | 3072000 | check | 0.719 | 0.515 | 0.719 | 0.733 [0.710, 0.754] | 0.752 | 90% |
| `ds_mini` |  | confidence | 0.654 | 0.531 | 0.656 | 0.659 [0.634, 0.682] | 0.671 | 76% |

Share of the pooled positives in the 10% of clips that hold the most of them: `adt_mini` 42%, `po_mini` 19%, `pstudio_mini` 25%, `ds_mini` 20%. Clips where the check's within-clip AUROC beats the confidence's: `adt_mini` 80%, `po_mini` 90%, `pstudio_mini` 86%, `ds_mini` 78%.

## source swap, GT u2 control (design 1)

| Subset | Rows | Score | Pooled | Clip only | Rank within clip | Within clip, mean [95% CI] | Within, median | Clips with within > 0.6 |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |
| `adt_mini` | 3014160 | check | 0.772 | 0.751 | 0.603 | 0.636 [0.605, 0.670] | 0.619 | 56% |
| `adt_mini` |  | confidence | 0.537 | 0.522 | 0.535 | 0.563 [0.532, 0.591] | 0.563 | 34% |
| `po_mini` | 3068544 | check | 0.680 | 0.548 | 0.670 | 0.671 [0.644, 0.696] | 0.679 | 82% |
| `po_mini` |  | confidence | 0.592 | 0.551 | 0.590 | 0.589 [0.566, 0.609] | 0.592 | 42% |
| `pstudio_mini` | 2550672 | check | 0.623 | 0.646 | 0.578 | 0.611 [0.584, 0.638] | 0.622 | 54% |
| `pstudio_mini` |  | confidence | 0.565 | 0.659 | 0.512 | 0.532 [0.491, 0.566] | 0.555 | 28% |
| `ds_mini` | 3072000 | check | 0.643 | 0.499 | 0.646 | 0.667 [0.646, 0.688] | 0.674 | 76% |
| `ds_mini` |  | confidence | 0.648 | 0.551 | 0.640 | 0.645 [0.619, 0.668] | 0.654 | 72% |

Share of the pooled positives in the 10% of clips that hold the most of them: `adt_mini` 42%, `po_mini` 23%, `pstudio_mini` 28%, `ds_mini` 21%. Clips where the check's within-clip AUROC beats the confidence's: `adt_mini` 66%, `po_mini` 88%, `pstudio_mini` 66%, `ds_mini` 56%.

## camera swap, SE(3) fit (design 1)

| Subset | Rows | Score | Pooled | Clip only | Rank within clip | Within clip, mean [95% CI] | Within, median | Clips with within > 0.6 |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |
| `adt_mini` | 968853 | check | 0.832 | 0.844 | 0.614 | 0.657 [0.623, 0.690] | 0.668 | 68% |
| `adt_mini` |  | confidence | 0.502 | 0.506 | 0.505 | 0.543 [0.509, 0.574] | 0.549 | 26% |
| `po_mini` | 867575 | check | 0.609 | 0.520 | 0.614 | 0.626 [0.606, 0.648] | 0.616 | 62% |
| `po_mini` |  | confidence | 0.568 | 0.530 | 0.576 | 0.575 [0.553, 0.595] | 0.578 | 40% |
| `pstudio_mini` | 771176 | check | 0.639 | 0.653 | 0.579 | 0.615 [0.584, 0.644] | 0.604 | 54% |
| `pstudio_mini` |  | confidence | 0.520 | 0.627 | 0.488 | 0.504 [0.471, 0.537] | 0.545 | 20% |
| `ds_mini` | 947537 | check | 0.635 | 0.546 | 0.626 | 0.638 [0.620, 0.655] | 0.645 | 72% |
| `ds_mini` |  | confidence | 0.639 | 0.546 | 0.631 | 0.636 [0.613, 0.659] | 0.640 | 66% |

Share of the pooled positives in the 10% of clips that hold the most of them: `adt_mini` 49%, `po_mini` 26%, `pstudio_mini` 28%, `ds_mini` 21%. Clips where the check's within-clip AUROC beats the confidence's: `adt_mini` 74%, `po_mini` 72%, `pstudio_mini` 76%, `ds_mini` 54%.

## ray center, K fit + R* (design 1, t_s = t_t)

| Subset | Rows | Score | Pooled | Clip only | Rank within clip | Within clip, mean [95% CI] | Within, median | Clips with within > 0.6 |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |
| `adt_mini` | 400850 | check | 0.707 | 0.742 | 0.558 | 0.634 [0.598, 0.673] | 0.627 | 56% |
| `adt_mini` |  | confidence | 0.628 | 0.594 | 0.606 | 0.646 [0.606, 0.682] | 0.632 | 60% |
| `po_mini` | 295708 | check | 0.576 | 0.487 | 0.581 | 0.592 [0.572, 0.611] | 0.595 | 46% |
| `po_mini` |  | confidence | 0.671 | 0.547 | 0.673 | 0.660 [0.633, 0.685] | 0.640 | 74% |
| `pstudio_mini` | 308609 | check | 0.601 | 0.624 | 0.538 | 0.563 [0.541, 0.582] | 0.564 | 34% |
| `pstudio_mini` |  | confidence | 0.719 | 0.683 | 0.611 | 0.655 [0.612, 0.691] | 0.671 | 74% |
| `ds_mini` | 450367 | check | 0.505 | 0.544 | 0.498 | 0.503 [0.483, 0.524] | 0.502 | 8% |
| `ds_mini` |  | confidence | 0.669 | 0.550 | 0.662 | 0.675 [0.653, 0.698] | 0.696 | 80% |

Share of the pooled positives in the 10% of clips that hold the most of them: `adt_mini` 43%, `po_mini` 26%, `pstudio_mini` 34%, `ds_mini` 22%. Clips where the check's within-clip AUROC beats the confidence's: `adt_mini` 44%, `po_mini` 30%, `pstudio_mini` 16%, `ds_mini` 4%.
