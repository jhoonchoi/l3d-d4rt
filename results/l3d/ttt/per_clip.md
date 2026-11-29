# TTT per-clip view

From `results/l3d/ttt/ttt.json` and `output/l3d/ttt_cache_test_refdepth.pkl` (`scripts/l3d/ttt_per_clip.py`). Per subset and measure: the median
per-clip change (APD: difference; errors: relative, RMS ratio for camera-frame parts), the share of clips whose
error went down (APD: went up), and the largest single clip's share of the pooled change (sum of |per-clip
deltas|; near 100% means one clip decides the pooled number).

## cs_lr3e-6_d0.03

| Measure | `adt_mini` median / better / top clip | `po_mini` median / better / top clip | `ds_mini` median / better / top clip |
| --- | ---: | ---: | ---: |
| APD, camera 0 | -0.0002 / 41% / 15% | +0.0005 / 57% / 16% | -0.0010 / 32% / 17% |
| EPE, camera 0 | -0.3% / 54% / 17% | -0.5% / 62% / 9% | +0.1% / 48% / 13% |
| self-frame squared error | -1.1% / 64% / 25% | -0.8% / 60% / 21% | -0.3% / 62% / 28% |
| camera-frame error, total (RMS) | +0.4% / 48% / 50% | -1.1% / 57% / 17% | -4.8% / 65% / 23% |
| camera-frame, gauge (RMS) | +2.3% / 32% / 55% | +1.8% / 35% / 18% | +2.0% / 40% / 13% |
| camera-frame, non-rigid (RMS) | -33.5% / 98% / 96% | -13.6% / 85% / 19% | -10.4% / 72% / 24% |
| camera-swap residual | -46.3% / 100% / 5% | -39.6% / 100% / 6% | -36.3% / 100% / 3% |
| pose error, rotation | +2.9% / 40% / 9% | +2.1% / 42% / 12% | -1.1% / 52% / 7% |
| pose error, translation | +5.5% / 35% / 23% | +10.4% / 20% / 7% | +20.0% / 12% / 14% |
| 3D error, T | -0.4% / 55% / 87% | +0.2% / 45% / 51% | -0.4% / 65% / 16% |
| 3D error, C | +7.6% / 38% / 89% | -1.1% / 52% / 96% | -13.8% / 78% / 19% |
| 3D error, total | +0.1% / 48% / 90% | +0.1% / 50% / 55% | -0.6% / 68% / 16% |

- `adt_mini`, one clip has >= 40% of the pooled change: cam_total: Apartment_release_decoration_seq131_5__c0.npz (50%); cam_gauge: Apartment_release_decoration_seq131_5__c0.npz (55%); cam_nonrigid: Apartment_release_decoration_seq131_5__c0.npz (96%); tsc_T: Apartment_release_golden_skeleton_seq100_4__c0.npz (87%); tsc_C: Apartment_release_golden_skeleton_seq100_4__c0.npz (89%); tsc_total: Apartment_release_golden_skeleton_seq100_4__c0.npz (90%)
- `po_mini`, one clip has >= 40% of the pooled change: tsc_T: seminar_g110_0315_ego1_15__c0.npz (51%); tsc_C: seminar_g110_0315_ego1_0__c0.npz (96%); tsc_total: seminar_g110_0315_ego1_0__c0.npz (55%)

## gt_lr3e-6_d0.03

| Measure | `adt_mini` median / better / top clip | `po_mini` median / better / top clip | `ds_mini` median / better / top clip |
| --- | ---: | ---: | ---: |
| APD, camera 0 | +0.0003 / 51% / 24% | +0.0009 / 57% / 15% | -0.0003 / 45% / 17% |
| EPE, camera 0 | -0.3% / 62% / 26% | -0.4% / 60% / 15% | +0.1% / 42% / 13% |
| self-frame squared error | +0.3% / 49% / 50% | -0.7% / 55% / 11% | -0.6% / 62% / 17% |
| camera-frame error, total (RMS) | -63.3% / 98% / 89% | -44.1% / 98% / 16% | -33.0% / 100% / 13% |
| camera-frame, gauge (RMS) | -69.8% / 98% / 89% | -65.9% / 100% / 18% | -68.5% / 100% / 6% |
| camera-frame, non-rigid (RMS) | -31.0% / 92% / 99% | -15.0% / 80% / 22% | -14.1% / 88% / 23% |
| camera-swap residual | -32.4% / 95% / 6% | -31.2% / 92% / 6% | -35.1% / 100% / 3% |
| pose error, rotation | -56.9% / 100% / 5% | -63.2% / 100% / 7% | -73.3% / 100% / 4% |
| pose error, translation | -65.3% / 98% / 25% | -64.0% / 100% / 8% | -66.9% / 100% / 5% |
| 3D error, T | +1.2% / 40% / 95% | -0.7% / 55% / 86% | -0.6% / 65% / 20% |
| 3D error, C | -84.5% / 95% / 68% | -79.5% / 100% / 90% | -67.7% / 100% / 11% |
| 3D error, total | -1.6% / 68% / 95% | -3.1% / 72% / 70% | -1.0% / 72% / 18% |

- `adt_mini`, one clip has >= 40% of the pooled change: self_sq: Apartment_release_decoration_seq131_5__c0.npz (50%); cam_total: Apartment_release_decoration_seq131_5__c0.npz (89%); cam_gauge: Apartment_release_decoration_seq131_5__c0.npz (89%); cam_nonrigid: Apartment_release_decoration_seq131_5__c0.npz (99%); tsc_T: Apartment_release_decoration_seq131_5__c0.npz (95%); tsc_C: Apartment_release_golden_skeleton_seq100_4__c0.npz (68%); tsc_total: Apartment_release_decoration_seq131_5__c0.npz (95%)
- `po_mini`, one clip has >= 40% of the pooled change: tsc_T: seminar_g110_0315_ego1_15__c0.npz (86%); tsc_C: seminar_g110_0315_ego1_0__c0.npz (90%); tsc_total: seminar_g110_0315_ego1_15__c0.npz (70%)

