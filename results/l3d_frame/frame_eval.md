# One-frame geometry: per-frame point error on the same design-6 rows

Error = mean 3D distance divided by the clip's median GT depth, after one scale per clip (primary) or per frame. Every model is scored on the rows all models answered. Lower is better except APD and delta < 1.25. Definitions: `l3d/frame_eval.py`.

Clips per subset: `adt_mini` 50, `ds_mini` 50, `po_mini` 50, `pstudio_mini` 40.

## Primary: EPE / median depth, per-clip scale

| Subset | Split | moge2 | pi3 | vggt | flow3r | opend4rt |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `adt_mini` | all | 0.1635 | 0.1299 | 0.2628 | 0.1333 | 0.1979 |
| `adt_mini` | static | 0.4692 | 0.3511 | 1.4833 | 0.3597 | 0.6888 |
| `adt_mini` | moving | 0.1434 | 0.1810 | 0.2456 | 0.1245 | 0.1601 |
| `ds_mini` | all | 0.0551 | 0.0555 | 0.0696 | 0.0610 | 0.0615 |
| `ds_mini` | static | 0.0533 | 0.0528 | 0.0707 | 0.0613 | 0.0678 |
| `ds_mini` | moving | 0.0640 | 0.0690 | 0.0746 | 0.0687 | 0.0456 |
| `po_mini` | all | 0.1190 | 0.0739 | 0.0971 | 0.0442 | 0.0678 |
| `po_mini` | static | 0.1674 | 0.1044 | 0.1235 | 0.0514 | 0.0976 |
| `po_mini` | moving | 0.0868 | 0.0645 | 0.0933 | 0.0511 | 0.0493 |
| `pstudio_mini` | all | 0.0890 | 0.1176 | 0.1002 | 0.0881 | 0.0546 |
| `pstudio_mini` | static | 0.1906 | 0.2122 | 0.1633 | 0.1688 | 0.2800 |
| `pstudio_mini` | moving | 0.0881 | 0.1174 | 0.0988 | 0.0877 | 0.0486 |

## Robustness: median over clips of the primary metric (the tables above average over clips)

| Subset | Split | moge2 | pi3 | vggt | flow3r | opend4rt |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `adt_mini` | all | 0.0790 | 0.0384 | 0.1014 | 0.0423 | 0.1199 |
| `adt_mini` | static | 0.0771 | 0.0328 | 0.0966 | 0.0371 | 0.1208 |
| `adt_mini` | moving | 0.1045 | 0.0855 | 0.1709 | 0.0619 | 0.1276 |
| `ds_mini` | all | 0.0508 | 0.0531 | 0.0617 | 0.0544 | 0.0534 |
| `ds_mini` | static | 0.0471 | 0.0444 | 0.0625 | 0.0528 | 0.0586 |
| `ds_mini` | moving | 0.0559 | 0.0569 | 0.0659 | 0.0592 | 0.0418 |
| `po_mini` | all | 0.1152 | 0.0683 | 0.1021 | 0.0412 | 0.0663 |
| `po_mini` | static | 0.1560 | 0.0711 | 0.1149 | 0.0428 | 0.0856 |
| `po_mini` | moving | 0.0756 | 0.0581 | 0.0880 | 0.0459 | 0.0455 |
| `pstudio_mini` | all | 0.0787 | 0.1052 | 0.0910 | 0.0755 | 0.0499 |
| `pstudio_mini` | static | 0.1258 | 0.1664 | 0.1656 | 0.1252 | 0.1968 |
| `pstudio_mini` | moving | 0.0787 | 0.1068 | 0.0890 | 0.0718 | 0.0436 |

## EPE / median depth, per-frame scale

| Subset | Split | moge2 | pi3 | vggt | flow3r | opend4rt |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `adt_mini` | all | 0.1412 | 0.1160 | 0.2247 | 0.1185 | 0.1912 |
| `adt_mini` | static | 0.4473 | 0.3515 | 1.4224 | 0.3655 | 0.6895 |
| `adt_mini` | moving | 0.1095 | 0.1356 | 0.1533 | 0.0815 | 0.1511 |
| `ds_mini` | all | 0.0531 | 0.0557 | 0.0700 | 0.0613 | 0.0622 |
| `ds_mini` | static | 0.0515 | 0.0530 | 0.0714 | 0.0617 | 0.0686 |
| `ds_mini` | moving | 0.0615 | 0.0691 | 0.0744 | 0.0688 | 0.0461 |
| `po_mini` | all | 0.0991 | 0.0752 | 0.0974 | 0.0454 | 0.0685 |
| `po_mini` | static | 0.1473 | 0.1070 | 0.1235 | 0.0538 | 0.0993 |
| `po_mini` | moving | 0.0710 | 0.0651 | 0.0934 | 0.0516 | 0.0501 |
| `pstudio_mini` | all | 0.0664 | 0.1161 | 0.0965 | 0.0841 | 0.0533 |
| `pstudio_mini` | static | 0.1710 | 0.2096 | 0.1610 | 0.1668 | 0.2693 |
| `pstudio_mini` | moving | 0.0658 | 0.1159 | 0.0948 | 0.0835 | 0.0490 |

## APD (WorldTrack thresholds), per-clip scale

| Subset | Split | moge2 | pi3 | vggt | flow3r | opend4rt |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `adt_mini` | all | 0.8749 | 0.9240 | 0.8182 | 0.9170 | 0.7895 |
| `adt_mini` | static | 0.8068 | 0.8754 | 0.7405 | 0.8629 | 0.6904 |
| `adt_mini` | moving | 0.8045 | 0.8132 | 0.7917 | 0.8405 | 0.8151 |
| `ds_mini` | all | 0.8034 | 0.8075 | 0.7504 | 0.7861 | 0.7810 |
| `ds_mini` | static | 0.8076 | 0.8156 | 0.7448 | 0.7817 | 0.7606 |
| `ds_mini` | moving | 0.7827 | 0.7709 | 0.7436 | 0.7728 | 0.8390 |
| `po_mini` | all | 0.5734 | 0.7621 | 0.5707 | 0.8114 | 0.7188 |
| `po_mini` | static | 0.4872 | 0.7009 | 0.4682 | 0.7681 | 0.6120 |
| `po_mini` | moving | 0.6181 | 0.7600 | 0.6182 | 0.7976 | 0.8048 |
| `pstudio_mini` | all | 0.7098 | 0.6365 | 0.6808 | 0.7282 | 0.8285 |
| `pstudio_mini` | static | 0.4990 | 0.4329 | 0.5099 | 0.5487 | 0.3578 |
| `pstudio_mini` | moving | 0.7122 | 0.6368 | 0.6840 | 0.7282 | 0.8458 |

## Depth AbsRel, per-clip scale

| Subset | Split | moge2 | pi3 | vggt | flow3r | opend4rt |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `adt_mini` | all | 0.0838 | 0.0628 | 0.1418 | 0.0677 | 0.0903 |
| `adt_mini` | moving | 0.3704 | 0.3994 | 0.4409 | 0.3010 | 0.2498 |
| `ds_mini` | all | 0.0528 | 0.0517 | 0.0577 | 0.0518 | 0.0589 |
| `ds_mini` | moving | 0.0799 | 0.0842 | 0.0943 | 0.0823 | 0.0599 |
| `po_mini` | all | 0.0908 | 0.0560 | 0.0499 | 0.0356 | 0.0510 |
| `po_mini` | moving | 0.1042 | 0.0748 | 0.0937 | 0.0603 | 0.0539 |
| `pstudio_mini` | all | 0.0626 | 0.0566 | 0.0577 | 0.0453 | 0.0348 |
| `pstudio_mini` | moving | 0.0624 | 0.0576 | 0.0565 | 0.0459 | 0.0293 |

## Depth delta < 1.25, per-clip scale

| Subset | Split | moge2 | pi3 | vggt | flow3r | opend4rt |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `adt_mini` | all | 0.9296 | 0.9401 | 0.8510 | 0.9394 | 0.9228 |
| `adt_mini` | moving | 0.6661 | 0.6566 | 0.5236 | 0.6833 | 0.6885 |
| `ds_mini` | all | 0.9711 | 0.9664 | 0.9643 | 0.9664 | 0.9659 |
| `ds_mini` | moving | 0.9355 | 0.9196 | 0.9193 | 0.9200 | 0.9713 |
| `po_mini` | all | 0.9333 | 0.9608 | 0.9680 | 0.9807 | 0.9750 |
| `po_mini` | moving | 0.8977 | 0.9462 | 0.9104 | 0.9571 | 0.9736 |
| `pstudio_mini` | all | 0.9811 | 0.9685 | 0.9730 | 0.9897 | 0.9870 |
| `pstudio_mini` | moving | 0.9821 | 0.9695 | 0.9748 | 0.9900 | 0.9957 |

## Image-plane error, median px at 256 px

| Subset | Split | moge2 | pi3 | vggt | flow3r | opend4rt |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `adt_mini` | all | 4.53 | 3.45 | 5.75 | 3.49 | 10.17 |
| `adt_mini` | moving | 4.13 | 3.35 | 7.02 | 2.54 | 18.81 |
| `ds_mini` | all | 1.78 | 1.93 | 4.32 | 3.13 | 0.73 |
| `ds_mini` | moving | 1.07 | 1.51 | 3.08 | 2.29 | 0.68 |
| `po_mini` | all | 8.53 | 4.11 | 14.76 | 3.08 | 5.92 |
| `po_mini` | moving | 7.16 | 3.31 | 12.31 | 2.60 | 5.12 |
| `pstudio_mini` | all | 13.29 | 26.06 | 16.23 | 17.73 | 8.91 |
| `pstudio_mini` | moving | 13.07 | 25.78 | 16.36 | 17.52 | 8.84 |

## Error vs point speed (per-clip scale)

| Subset | Split | moge2 | pi3 | vggt | flow3r | opend4rt |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `adt_mini` | speed:still | 0.4692 | 0.3506 | 1.4756 | 0.3591 | 0.6802 |
| `adt_mini` | speed:slow | 0.0910 | 0.0805 | 0.1138 | 0.0754 | 0.1575 |
| `adt_mini` | speed:medium | 0.1242 | 0.2139 | 1.2838 | 0.2154 | 0.1848 |
| `adt_mini` | speed:fast | 0.2085 | 0.3344 | 0.4283 | 0.1740 | 0.1702 |
| `ds_mini` | speed:still | 0.0534 | 0.0532 | 0.0699 | 0.0607 | 0.0656 |
| `ds_mini` | speed:slow | 0.0659 | 0.0717 | 0.0780 | 0.0725 | 0.0472 |
| `ds_mini` | speed:medium | 0.0711 | 0.0808 | 0.0784 | 0.0814 | 0.0443 |
| `ds_mini` | speed:fast | 0.1041 | 0.1138 | 0.1103 | 0.1177 | 0.0545 |
| `po_mini` | speed:still | 0.1553 | 0.0951 | 0.1171 | 0.0490 | 0.0905 |
| `po_mini` | speed:slow | 0.0876 | 0.0586 | 0.0838 | 0.0459 | 0.0473 |
| `po_mini` | speed:medium | 0.0967 | 0.0808 | 0.1148 | 0.0631 | 0.0651 |
| `po_mini` | speed:fast | 0.1164 | 0.0942 | 0.1228 | 0.0747 | 0.0863 |
| `pstudio_mini` | speed:still | 0.1087 | 0.1378 | 0.1105 | 0.1074 | 0.1121 |
| `pstudio_mini` | speed:slow | 0.0963 | 0.1392 | 0.1101 | 0.0994 | 0.0546 |
| `pstudio_mini` | speed:medium | 0.0877 | 0.1122 | 0.0912 | 0.0828 | 0.0456 |
| `pstudio_mini` | speed:fast | 0.1844 | 0.1362 | 0.1624 | 0.1120 | 0.0712 |

## Error vs depth (per-clip scale)

| Subset | Split | moge2 | pi3 | vggt | flow3r | opend4rt |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `adt_mini` | depth:near | 0.0751 | 0.0539 | 0.0945 | 0.0558 | 0.1020 |
| `adt_mini` | depth:mid | 0.0706 | 0.0552 | 0.1353 | 0.0589 | 0.1001 |
| `adt_mini` | depth:far | 0.5600 | 0.4391 | 1.1386 | 0.4398 | 0.8287 |
| `ds_mini` | depth:near | 0.0526 | 0.0486 | 0.0622 | 0.0501 | 0.0589 |
| `ds_mini` | depth:mid | 0.0518 | 0.0515 | 0.0646 | 0.0560 | 0.0538 |
| `ds_mini` | depth:far | 0.0731 | 0.0782 | 0.1048 | 0.0910 | 0.1065 |
| `po_mini` | depth:near | 0.0860 | 0.0476 | 0.0807 | 0.0402 | 0.0476 |
| `po_mini` | depth:mid | 0.0954 | 0.0509 | 0.0881 | 0.0391 | 0.0581 |
| `po_mini` | depth:far | 0.2086 | 0.1644 | 0.1452 | 0.0654 | 0.1205 |
| `pstudio_mini` | depth:near | 0.1495 | 0.1329 | 0.1465 | 0.0913 | 0.0948 |
| `pstudio_mini` | depth:mid | 0.0845 | 0.1068 | 0.0856 | 0.0812 | 0.0514 |
| `pstudio_mini` | depth:far | 0.2173 | 0.3630 | 0.4214 | 0.2749 | 0.0901 |

## World consistency: frame t in camera 0, per-clip Sim(3), EPE / median depth

| Subset | Split | moge2 | pi3 | vggt | flow3r | opend4rt |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `adt_mini` | all | n/a | 0.0584 | 0.1458 | 0.0628 | 0.1514 |
| `adt_mini` | moving | n/a | 0.1653 | 0.2069 | 0.1113 | 0.1954 |
| `ds_mini` | all | n/a | 0.0482 | 0.0512 | 0.0481 | 0.0558 |
| `ds_mini` | moving | n/a | 0.0669 | 0.0672 | 0.0658 | 0.0481 |
| `po_mini` | all | n/a | 0.0804 | 0.0639 | 0.0372 | 0.0594 |
| `po_mini` | moving | n/a | 0.0702 | 0.0808 | 0.0490 | 0.0528 |
| `pstudio_mini` | all | n/a | 0.0319 | 0.0398 | 0.0311 | 0.0301 |
| `pstudio_mini` | moving | n/a | 0.0317 | 0.0395 | 0.0310 | 0.0289 |

## Consistency over time

| Subset | Metric | moge2 | pi3 | vggt | flow3r | opend4rt |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `adt_mini` | scale drift (std log s_t) | 0.0543 | 0.0378 | 0.0802 | 0.0387 | 0.0308 |
| `adt_mini` | static depth jitter | 0.0326 | 0.0065 | 0.0200 | 0.0076 | 0.0118 |
| `ds_mini` | scale drift (std log s_t) | 0.0205 | 0.0125 | 0.0124 | 0.0120 | 0.0113 |
| `ds_mini` | static depth jitter | 0.0157 | 0.0034 | 0.0038 | 0.0035 | 0.0047 |
| `po_mini` | scale drift (std log s_t) | 0.0570 | 0.0154 | 0.0175 | 0.0135 | 0.0178 |
| `po_mini` | static depth jitter | 0.0571 | 0.0098 | 0.0087 | 0.0048 | 0.0119 |
| `pstudio_mini` | scale drift (std log s_t) | 0.0543 | 0.0230 | 0.0297 | 0.0245 | 0.0166 |
| `pstudio_mini` | static depth jitter | 0.0748 | 0.0187 | 0.0236 | 0.0143 | 0.0230 |

## Pairwise verdicts (paired bootstrap over clips, margin 5%)

`better` / `worse`: B vs A, CI of the mean difference excludes 0 and the relative difference is at least 5%; `equal`: CI within +-5% of A's mean; otherwise `uncertain`.

| Subset | B vs A | Metric | Split | A | B | rel | 95% CI of B - A | Verdict |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| `adt_mini` | pi3 vs moge2 | epe_clip | all | 0.1635 | 0.1299 | -20.5% | [-0.0568, -0.0100] | better |
| `adt_mini` | pi3 vs moge2 | epe_frame | all | 0.1412 | 0.1160 | -17.8% | [-0.0427, -0.0080] | better |
| `adt_mini` | pi3 vs moge2 | apd_clip | all | 0.8749 | 0.9240 | +5.6% | [+0.0255, +0.0718] | better |
| `adt_mini` | pi3 vs moge2 | epe_clip | static | 0.4692 | 0.3511 | -25.2% | [-0.2297, -0.0298] | better |
| `adt_mini` | pi3 vs moge2 | epe_frame | static | 0.4473 | 0.3515 | -21.4% | [-0.1812, -0.0248] | better |
| `adt_mini` | pi3 vs moge2 | apd_clip | static | 0.8068 | 0.8754 | +8.5% | [+0.0297, +0.1039] | better |
| `adt_mini` | pi3 vs moge2 | epe_clip | moving | 0.1434 | 0.1810 | +26.2% | [-0.0344, +0.1483] | uncertain |
| `adt_mini` | pi3 vs moge2 | epe_frame | moving | 0.1095 | 0.1356 | +23.8% | [-0.0317, +0.1189] | uncertain |
| `adt_mini` | pi3 vs moge2 | apd_clip | moving | 0.8045 | 0.8132 | +1.1% | [-0.0480, +0.0678] | uncertain |
| `adt_mini` | vggt vs moge2 | epe_clip | all | 0.1635 | 0.2628 | +60.8% | [-0.0368, +0.2370] | uncertain |
| `adt_mini` | vggt vs moge2 | epe_frame | all | 0.1412 | 0.2247 | +59.2% | [-0.0270, +0.2021] | uncertain |
| `adt_mini` | vggt vs moge2 | apd_clip | all | 0.8749 | 0.8182 | -6.5% | [-0.1007, -0.0178] | worse |
| `adt_mini` | vggt vs moge2 | epe_clip | static | 0.4692 | 1.4833 | +216.1% | [-0.1393, +2.6867] | uncertain |
| `adt_mini` | vggt vs moge2 | epe_frame | static | 0.4473 | 1.4224 | +218.0% | [-0.0590, +2.4075] | uncertain |
| `adt_mini` | vggt vs moge2 | apd_clip | static | 0.8068 | 0.7405 | -8.2% | [-0.1191, -0.0136] | worse |
| `adt_mini` | vggt vs moge2 | epe_clip | moving | 0.1434 | 0.2456 | +71.3% | [-0.0023, +0.2379] | uncertain |
| `adt_mini` | vggt vs moge2 | epe_frame | moving | 0.1095 | 0.1533 | +40.0% | [-0.0229, +0.1031] | uncertain |
| `adt_mini` | vggt vs moge2 | apd_clip | moving | 0.8045 | 0.7917 | -1.6% | [-0.0818, +0.0640] | uncertain |
| `adt_mini` | flow3r vs moge2 | epe_clip | all | 0.1635 | 0.1333 | -18.5% | [-0.0590, -0.0015] | better |
| `adt_mini` | flow3r vs moge2 | epe_frame | all | 0.1412 | 0.1185 | -16.1% | [-0.0461, -0.0002] | better |
| `adt_mini` | flow3r vs moge2 | apd_clip | all | 0.8749 | 0.9170 | +4.8% | [+0.0124, +0.0677] | uncertain |
| `adt_mini` | flow3r vs moge2 | epe_clip | static | 0.4692 | 0.3597 | -23.4% | [-0.2512, -0.0075] | better |
| `adt_mini` | flow3r vs moge2 | epe_frame | static | 0.4473 | 0.3655 | -18.3% | [-0.1933, -0.0056] | better |
| `adt_mini` | flow3r vs moge2 | apd_clip | static | 0.8068 | 0.8629 | +6.9% | [+0.0126, +0.0977] | better |
| `adt_mini` | flow3r vs moge2 | epe_clip | moving | 0.1434 | 0.1245 | -13.2% | [-0.0734, +0.0341] | uncertain |
| `adt_mini` | flow3r vs moge2 | epe_frame | moving | 0.1095 | 0.0815 | -25.6% | [-0.0819, +0.0110] | uncertain |
| `adt_mini` | flow3r vs moge2 | apd_clip | moving | 0.8045 | 0.8405 | +4.5% | [-0.0240, +0.1036] | uncertain |
| `adt_mini` | opend4rt vs moge2 | epe_clip | all | 0.1635 | 0.1979 | +21.1% | [-0.0360, +0.0993] | uncertain |
| `adt_mini` | opend4rt vs moge2 | epe_frame | all | 0.1412 | 0.1912 | +35.4% | [-0.0127, +0.1091] | uncertain |
| `adt_mini` | opend4rt vs moge2 | apd_clip | all | 0.8749 | 0.7895 | -9.8% | [-0.1247, -0.0479] | worse |
| `adt_mini` | opend4rt vs moge2 | epe_clip | static | 0.4692 | 0.6888 | +46.8% | [-0.1713, +0.6744] | uncertain |
| `adt_mini` | opend4rt vs moge2 | epe_frame | static | 0.4473 | 0.6895 | +54.1% | [-0.1517, +0.7423] | uncertain |
| `adt_mini` | opend4rt vs moge2 | apd_clip | static | 0.8068 | 0.6904 | -14.4% | [-0.1720, -0.0604] | worse |
| `adt_mini` | opend4rt vs moge2 | epe_clip | moving | 0.1434 | 0.1601 | +11.6% | [-0.0756, +0.1018] | uncertain |
| `adt_mini` | opend4rt vs moge2 | epe_frame | moving | 0.1095 | 0.1511 | +38.0% | [-0.0522, +0.1277] | uncertain |
| `adt_mini` | opend4rt vs moge2 | apd_clip | moving | 0.8045 | 0.8151 | +1.3% | [-0.1092, +0.1364] | uncertain |
| `adt_mini` | vggt vs pi3 | epe_clip | all | 0.1299 | 0.2628 | +102.3% | [-0.0004, +0.2746] | uncertain |
| `adt_mini` | vggt vs pi3 | epe_frame | all | 0.1160 | 0.2247 | +93.6% | [-0.0023, +0.2341] | uncertain |
| `adt_mini` | vggt vs pi3 | apd_clip | all | 0.9240 | 0.8182 | -11.4% | [-0.1492, -0.0686] | worse |
| `adt_mini` | vggt vs pi3 | epe_clip | static | 0.3511 | 1.4833 | +322.5% | [-0.0782, +2.8515] | uncertain |
| `adt_mini` | vggt vs pi3 | epe_frame | static | 0.3515 | 1.4224 | +304.7% | [-0.0117, +2.5718] | uncertain |
| `adt_mini` | vggt vs pi3 | apd_clip | static | 0.8754 | 0.7405 | -15.4% | [-0.2034, -0.0691] | worse |
| `adt_mini` | vggt vs pi3 | epe_clip | moving | 0.1810 | 0.2456 | +35.7% | [-0.1191, +0.2315] | uncertain |
| `adt_mini` | vggt vs pi3 | epe_frame | moving | 0.1356 | 0.1533 | +13.1% | [-0.1358, +0.1175] | uncertain |
| `adt_mini` | vggt vs pi3 | apd_clip | moving | 0.8132 | 0.7917 | -2.6% | [-0.1074, +0.0759] | uncertain |
| `adt_mini` | flow3r vs pi3 | epe_clip | all | 0.1299 | 0.1333 | +2.6% | [-0.0050, +0.0122] | uncertain |
| `adt_mini` | flow3r vs pi3 | epe_frame | all | 0.1160 | 0.1185 | +2.1% | [-0.0051, +0.0108] | uncertain |
| `adt_mini` | flow3r vs pi3 | apd_clip | all | 0.9240 | 0.9170 | -0.8% | [-0.0257, +0.0064] | equal |
| `adt_mini` | flow3r vs pi3 | epe_clip | static | 0.3511 | 0.3597 | +2.5% | [-0.0325, +0.0488] | uncertain |
| `adt_mini` | flow3r vs pi3 | epe_frame | static | 0.3515 | 0.3655 | +4.0% | [-0.0276, +0.0555] | uncertain |
| `adt_mini` | flow3r vs pi3 | apd_clip | static | 0.8754 | 0.8629 | -1.4% | [-0.0364, +0.0075] | equal |
| `adt_mini` | flow3r vs pi3 | epe_clip | moving | 0.1810 | 0.1245 | -31.2% | [-0.1894, +0.0155] | uncertain |
| `adt_mini` | flow3r vs pi3 | epe_frame | moving | 0.1356 | 0.0815 | -39.9% | [-0.1792, +0.0125] | uncertain |
| `adt_mini` | flow3r vs pi3 | apd_clip | moving | 0.8132 | 0.8405 | +3.4% | [-0.0254, +0.1084] | uncertain |
| `adt_mini` | opend4rt vs pi3 | epe_clip | all | 0.1299 | 0.1979 | +52.4% | [+0.0115, +0.1194] | worse |
| `adt_mini` | opend4rt vs pi3 | epe_frame | all | 0.1160 | 0.1912 | +64.8% | [+0.0239, +0.1250] | worse |
| `adt_mini` | opend4rt vs pi3 | apd_clip | all | 0.9240 | 0.7895 | -14.6% | [-0.1743, -0.0975] | worse |
| `adt_mini` | opend4rt vs pi3 | epe_clip | static | 0.3511 | 0.6888 | +96.2% | [-0.0384, +0.8517] | uncertain |
| `adt_mini` | opend4rt vs pi3 | epe_frame | static | 0.3515 | 0.6895 | +96.2% | [-0.0500, +0.8756] | uncertain |
| `adt_mini` | opend4rt vs pi3 | apd_clip | static | 0.8754 | 0.6904 | -21.1% | [-0.2501, -0.1253] | worse |
| `adt_mini` | opend4rt vs pi3 | epe_clip | moving | 0.1810 | 0.1601 | -11.6% | [-0.2064, +0.0988] | uncertain |
| `adt_mini` | opend4rt vs pi3 | epe_frame | moving | 0.1356 | 0.1511 | +11.5% | [-0.1556, +0.1285] | uncertain |
| `adt_mini` | opend4rt vs pi3 | apd_clip | moving | 0.8132 | 0.8151 | +0.2% | [-0.1164, +0.1355] | uncertain |
| `adt_mini` | flow3r vs vggt | epe_clip | all | 0.2628 | 0.1333 | -49.3% | [-0.2755, +0.0026] | uncertain |
| `adt_mini` | flow3r vs vggt | epe_frame | all | 0.2247 | 0.1185 | -47.3% | [-0.2378, +0.0050] | uncertain |
| `adt_mini` | flow3r vs vggt | apd_clip | all | 0.8182 | 0.9170 | +12.1% | [+0.0608, +0.1425] | better |
| `adt_mini` | flow3r vs vggt | epe_clip | static | 1.4833 | 0.3597 | -75.8% | [-2.8253, +0.0873] | uncertain |
| `adt_mini` | flow3r vs vggt | epe_frame | static | 1.4224 | 0.3655 | -74.3% | [-2.5323, +0.0182] | uncertain |
| `adt_mini` | flow3r vs vggt | apd_clip | static | 0.7405 | 0.8629 | +16.5% | [+0.0608, +0.1864] | better |
| `adt_mini` | flow3r vs vggt | epe_clip | moving | 0.2456 | 0.1245 | -49.3% | [-0.2464, -0.0245] | better |
| `adt_mini` | flow3r vs vggt | epe_frame | moving | 0.1533 | 0.0815 | -46.8% | [-0.1199, -0.0243] | better |
| `adt_mini` | flow3r vs vggt | apd_clip | moving | 0.7917 | 0.8405 | +6.2% | [-0.0136, +0.1110] | uncertain |
| `adt_mini` | opend4rt vs vggt | epe_clip | all | 0.2628 | 0.1979 | -24.7% | [-0.2114, +0.0495] | uncertain |
| `adt_mini` | opend4rt vs vggt | epe_frame | all | 0.2247 | 0.1912 | -14.9% | [-0.1646, +0.0578] | uncertain |
| `adt_mini` | opend4rt vs vggt | apd_clip | all | 0.8182 | 0.7895 | -3.5% | [-0.0741, +0.0171] | uncertain |
| `adt_mini` | opend4rt vs vggt | epe_clip | static | 1.4833 | 0.6888 | -53.6% | [-2.4305, +0.2739] | uncertain |
| `adt_mini` | opend4rt vs vggt | epe_frame | static | 1.4224 | 0.6895 | -51.5% | [-2.1432, +0.1884] | uncertain |
| `adt_mini` | opend4rt vs vggt | apd_clip | static | 0.7405 | 0.6904 | -6.8% | [-0.1053, +0.0078] | uncertain |
| `adt_mini` | opend4rt vs vggt | epe_clip | moving | 0.2456 | 0.1601 | -34.8% | [-0.2199, +0.0182] | uncertain |
| `adt_mini` | opend4rt vs vggt | epe_frame | moving | 0.1533 | 0.1511 | -1.4% | [-0.0614, +0.0618] | uncertain |
| `adt_mini` | opend4rt vs vggt | apd_clip | moving | 0.7917 | 0.8151 | +3.0% | [-0.0705, +0.1122] | uncertain |
| `adt_mini` | opend4rt vs flow3r | epe_clip | all | 0.1333 | 0.1979 | +48.5% | [+0.0107, +0.1143] | worse |
| `adt_mini` | opend4rt vs flow3r | epe_frame | all | 0.1185 | 0.1912 | +61.4% | [+0.0238, +0.1207] | worse |
| `adt_mini` | opend4rt vs flow3r | apd_clip | all | 0.9170 | 0.7895 | -13.9% | [-0.1720, -0.0829] | worse |
| `adt_mini` | opend4rt vs flow3r | epe_clip | static | 0.3597 | 0.6888 | +91.5% | [-0.0240, +0.8312] | uncertain |
| `adt_mini` | opend4rt vs flow3r | epe_frame | static | 0.3655 | 0.6895 | +88.6% | [-0.0354, +0.8386] | uncertain |
| `adt_mini` | opend4rt vs flow3r | apd_clip | static | 0.8629 | 0.6904 | -20.0% | [-0.2356, -0.1111] | worse |
| `adt_mini` | opend4rt vs flow3r | epe_clip | moving | 0.1245 | 0.1601 | +28.6% | [-0.0287, +0.1044] | uncertain |
| `adt_mini` | opend4rt vs flow3r | epe_frame | moving | 0.0815 | 0.1511 | +85.4% | [+0.0133, +0.1318] | worse |
| `adt_mini` | opend4rt vs flow3r | apd_clip | moving | 0.8405 | 0.8151 | -3.0% | [-0.1336, +0.0810] | uncertain |
| `ds_mini` | pi3 vs moge2 | epe_clip | all | 0.0551 | 0.0555 | +0.8% | [-0.0043, +0.0049] | uncertain |
| `ds_mini` | pi3 vs moge2 | epe_frame | all | 0.0531 | 0.0557 | +5.0% | [-0.0022, +0.0070] | uncertain |
| `ds_mini` | pi3 vs moge2 | apd_clip | all | 0.8034 | 0.8075 | +0.5% | [-0.0138, +0.0211] | equal |
| `ds_mini` | pi3 vs moge2 | epe_clip | static | 0.0533 | 0.0528 | -0.9% | [-0.0059, +0.0047] | uncertain |
| `ds_mini` | pi3 vs moge2 | epe_frame | static | 0.0515 | 0.0530 | +2.9% | [-0.0041, +0.0069] | uncertain |
| `ds_mini` | pi3 vs moge2 | apd_clip | static | 0.8076 | 0.8156 | +1.0% | [-0.0126, +0.0283] | equal |
| `ds_mini` | pi3 vs moge2 | epe_clip | moving | 0.0640 | 0.0690 | +7.8% | [-0.0014, +0.0115] | uncertain |
| `ds_mini` | pi3 vs moge2 | epe_frame | moving | 0.0615 | 0.0691 | +12.4% | [+0.0016, +0.0138] | worse |
| `ds_mini` | pi3 vs moge2 | apd_clip | moving | 0.7827 | 0.7709 | -1.5% | [-0.0324, +0.0085] | equal |
| `ds_mini` | vggt vs moge2 | epe_clip | all | 0.0551 | 0.0696 | +26.4% | [+0.0076, +0.0210] | worse |
| `ds_mini` | vggt vs moge2 | epe_frame | all | 0.0531 | 0.0700 | +31.9% | [+0.0105, +0.0230] | worse |
| `ds_mini` | vggt vs moge2 | apd_clip | all | 0.8034 | 0.7504 | -6.6% | [-0.0785, -0.0271] | worse |
| `ds_mini` | vggt vs moge2 | epe_clip | static | 0.0533 | 0.0707 | +32.7% | [+0.0080, +0.0264] | worse |
| `ds_mini` | vggt vs moge2 | epe_frame | static | 0.0515 | 0.0714 | +38.7% | [+0.0114, +0.0287] | worse |
| `ds_mini` | vggt vs moge2 | apd_clip | static | 0.8076 | 0.7448 | -7.8% | [-0.0950, -0.0296] | worse |
| `ds_mini` | vggt vs moge2 | epe_clip | moving | 0.0640 | 0.0746 | +16.6% | [+0.0047, +0.0166] | worse |
| `ds_mini` | vggt vs moge2 | epe_frame | moving | 0.0615 | 0.0744 | +20.9% | [+0.0071, +0.0187] | worse |
| `ds_mini` | vggt vs moge2 | apd_clip | moving | 0.7827 | 0.7436 | -5.0% | [-0.0621, -0.0160] | uncertain |
| `ds_mini` | flow3r vs moge2 | epe_clip | all | 0.0551 | 0.0610 | +10.7% | [-0.0002, +0.0114] | uncertain |
| `ds_mini` | flow3r vs moge2 | epe_frame | all | 0.0531 | 0.0613 | +15.5% | [+0.0025, +0.0136] | worse |
| `ds_mini` | flow3r vs moge2 | apd_clip | all | 0.8034 | 0.7861 | -2.2% | [-0.0362, +0.0024] | equal |
| `ds_mini` | flow3r vs moge2 | epe_clip | static | 0.0533 | 0.0613 | +15.0% | [+0.0009, +0.0148] | worse |
| `ds_mini` | flow3r vs moge2 | epe_frame | static | 0.0515 | 0.0617 | +19.9% | [+0.0030, +0.0170] | worse |
| `ds_mini` | flow3r vs moge2 | apd_clip | static | 0.8076 | 0.7817 | -3.2% | [-0.0493, -0.0018] | uncertain |
| `ds_mini` | flow3r vs moge2 | epe_clip | moving | 0.0640 | 0.0687 | +7.4% | [-0.0022, +0.0120] | uncertain |
| `ds_mini` | flow3r vs moge2 | epe_frame | moving | 0.0615 | 0.0688 | +11.9% | [+0.0006, +0.0145] | worse |
| `ds_mini` | flow3r vs moge2 | apd_clip | moving | 0.7827 | 0.7728 | -1.3% | [-0.0336, +0.0124] | equal |
| `ds_mini` | opend4rt vs moge2 | epe_clip | all | 0.0551 | 0.0615 | +11.7% | [-0.0027, +0.0147] | uncertain |
| `ds_mini` | opend4rt vs moge2 | epe_frame | all | 0.0531 | 0.0622 | +17.3% | [+0.0009, +0.0170] | worse |
| `ds_mini` | opend4rt vs moge2 | apd_clip | all | 0.8034 | 0.7810 | -2.8% | [-0.0515, +0.0089] | uncertain |
| `ds_mini` | opend4rt vs moge2 | epe_clip | static | 0.0533 | 0.0678 | +27.2% | [+0.0048, +0.0232] | worse |
| `ds_mini` | opend4rt vs moge2 | epe_frame | static | 0.0515 | 0.0686 | +33.3% | [+0.0082, +0.0253] | worse |
| `ds_mini` | opend4rt vs moge2 | apd_clip | static | 0.8076 | 0.7606 | -5.8% | [-0.0772, -0.0140] | worse |
| `ds_mini` | opend4rt vs moge2 | epe_clip | moving | 0.0640 | 0.0456 | -28.8% | [-0.0287, -0.0094] | better |
| `ds_mini` | opend4rt vs moge2 | epe_frame | moving | 0.0615 | 0.0461 | -25.1% | [-0.0252, -0.0069] | better |
| `ds_mini` | opend4rt vs moge2 | apd_clip | moving | 0.7827 | 0.8390 | +7.2% | [+0.0240, +0.0873] | better |
| `ds_mini` | vggt vs pi3 | epe_clip | all | 0.0555 | 0.0696 | +25.4% | [+0.0088, +0.0199] | worse |
| `ds_mini` | vggt vs pi3 | epe_frame | all | 0.0557 | 0.0700 | +25.6% | [+0.0092, +0.0199] | worse |
| `ds_mini` | vggt vs pi3 | apd_clip | all | 0.8075 | 0.7504 | -7.1% | [-0.0799, -0.0362] | worse |
| `ds_mini` | vggt vs pi3 | epe_clip | static | 0.0528 | 0.0707 | +33.9% | [+0.0109, +0.0262] | worse |
| `ds_mini` | vggt vs pi3 | epe_frame | static | 0.0530 | 0.0714 | +34.9% | [+0.0116, +0.0261] | worse |
| `ds_mini` | vggt vs pi3 | apd_clip | static | 0.8156 | 0.7448 | -8.7% | [-0.1017, -0.0443] | worse |
| `ds_mini` | vggt vs pi3 | epe_clip | moving | 0.0690 | 0.0746 | +8.1% | [-0.0004, +0.0111] | uncertain |
| `ds_mini` | vggt vs pi3 | epe_frame | moving | 0.0691 | 0.0744 | +7.6% | [-0.0008, +0.0107] | uncertain |
| `ds_mini` | vggt vs pi3 | apd_clip | moving | 0.7709 | 0.7436 | -3.5% | [-0.0453, -0.0081] | uncertain |
| `ds_mini` | flow3r vs pi3 | epe_clip | all | 0.0555 | 0.0610 | +9.9% | [+0.0024, +0.0085] | worse |
| `ds_mini` | flow3r vs pi3 | epe_frame | all | 0.0557 | 0.0613 | +10.0% | [+0.0026, +0.0084] | worse |
| `ds_mini` | flow3r vs pi3 | apd_clip | all | 0.8075 | 0.7861 | -2.6% | [-0.0358, -0.0069] | equal |
| `ds_mini` | flow3r vs pi3 | epe_clip | static | 0.0528 | 0.0613 | +16.1% | [+0.0039, +0.0131] | worse |
| `ds_mini` | flow3r vs pi3 | epe_frame | static | 0.0530 | 0.0617 | +16.5% | [+0.0047, +0.0130] | worse |
| `ds_mini` | flow3r vs pi3 | apd_clip | static | 0.8156 | 0.7817 | -4.2% | [-0.0538, -0.0146] | uncertain |
| `ds_mini` | flow3r vs pi3 | epe_clip | moving | 0.0690 | 0.0687 | -0.4% | [-0.0028, +0.0021] | equal |
| `ds_mini` | flow3r vs pi3 | epe_frame | moving | 0.0691 | 0.0688 | -0.4% | [-0.0027, +0.0021] | equal |
| `ds_mini` | flow3r vs pi3 | apd_clip | moving | 0.7709 | 0.7728 | +0.3% | [-0.0100, +0.0147] | equal |
| `ds_mini` | opend4rt vs pi3 | epe_clip | all | 0.0555 | 0.0615 | +10.8% | [-0.0013, +0.0134] | uncertain |
| `ds_mini` | opend4rt vs pi3 | epe_frame | all | 0.0557 | 0.0622 | +11.7% | [-0.0006, +0.0137] | uncertain |
| `ds_mini` | opend4rt vs pi3 | apd_clip | all | 0.8075 | 0.7810 | -3.3% | [-0.0549, +0.0019] | uncertain |
| `ds_mini` | opend4rt vs pi3 | epe_clip | static | 0.0528 | 0.0678 | +28.4% | [+0.0079, +0.0222] | worse |
| `ds_mini` | opend4rt vs pi3 | epe_frame | static | 0.0530 | 0.0686 | +29.6% | [+0.0092, +0.0223] | worse |
| `ds_mini` | opend4rt vs pi3 | apd_clip | static | 0.8156 | 0.7606 | -6.7% | [-0.0828, -0.0268] | worse |
| `ds_mini` | opend4rt vs pi3 | epe_clip | moving | 0.0690 | 0.0456 | -34.0% | [-0.0363, -0.0131] | better |
| `ds_mini` | opend4rt vs pi3 | epe_frame | moving | 0.0691 | 0.0461 | -33.4% | [-0.0360, -0.0128] | better |
| `ds_mini` | opend4rt vs pi3 | apd_clip | moving | 0.7709 | 0.8390 | +8.8% | [+0.0315, +0.1066] | better |
| `ds_mini` | flow3r vs vggt | epe_clip | all | 0.0696 | 0.0610 | -12.4% | [-0.0135, -0.0040] | better |
| `ds_mini` | flow3r vs vggt | epe_frame | all | 0.0700 | 0.0613 | -12.4% | [-0.0136, -0.0041] | better |
| `ds_mini` | flow3r vs vggt | apd_clip | all | 0.7504 | 0.7861 | +4.8% | [+0.0168, +0.0564] | uncertain |
| `ds_mini` | flow3r vs vggt | epe_clip | static | 0.0707 | 0.0613 | -13.3% | [-0.0153, -0.0041] | better |
| `ds_mini` | flow3r vs vggt | epe_frame | static | 0.0714 | 0.0617 | -13.6% | [-0.0155, -0.0042] | better |
| `ds_mini` | flow3r vs vggt | apd_clip | static | 0.7448 | 0.7817 | +5.0% | [+0.0149, +0.0609] | uncertain |
| `ds_mini` | flow3r vs vggt | epe_clip | moving | 0.0746 | 0.0687 | -7.9% | [-0.0117, +0.0003] | uncertain |
| `ds_mini` | flow3r vs vggt | epe_frame | moving | 0.0744 | 0.0688 | -7.4% | [-0.0113, +0.0007] | uncertain |
| `ds_mini` | flow3r vs vggt | apd_clip | moving | 0.7436 | 0.7728 | +3.9% | [+0.0104, +0.0477] | uncertain |
| `ds_mini` | opend4rt vs vggt | epe_clip | all | 0.0696 | 0.0615 | -11.6% | [-0.0179, +0.0011] | uncertain |
| `ds_mini` | opend4rt vs vggt | epe_frame | all | 0.0700 | 0.0622 | -11.1% | [-0.0174, +0.0012] | uncertain |
| `ds_mini` | opend4rt vs vggt | apd_clip | all | 0.7504 | 0.7810 | +4.1% | [-0.0069, +0.0700] | uncertain |
| `ds_mini` | opend4rt vs vggt | epe_clip | static | 0.0707 | 0.0678 | -4.1% | [-0.0139, +0.0072] | uncertain |
| `ds_mini` | opend4rt vs vggt | epe_frame | static | 0.0714 | 0.0686 | -3.9% | [-0.0136, +0.0071] | uncertain |
| `ds_mini` | opend4rt vs vggt | apd_clip | static | 0.7448 | 0.7606 | +2.1% | [-0.0255, +0.0600] | uncertain |
| `ds_mini` | opend4rt vs vggt | epe_clip | moving | 0.0746 | 0.0456 | -38.9% | [-0.0392, -0.0194] | better |
| `ds_mini` | opend4rt vs vggt | epe_frame | moving | 0.0744 | 0.0461 | -38.1% | [-0.0380, -0.0188] | better |
| `ds_mini` | opend4rt vs vggt | apd_clip | moving | 0.7436 | 0.8390 | +12.8% | [+0.0582, +0.1315] | better |
| `ds_mini` | opend4rt vs flow3r | epe_clip | all | 0.0610 | 0.0615 | +0.9% | [-0.0080, +0.0093] | uncertain |
| `ds_mini` | opend4rt vs flow3r | epe_frame | all | 0.0613 | 0.0622 | +1.5% | [-0.0075, +0.0097] | uncertain |
| `ds_mini` | opend4rt vs flow3r | apd_clip | all | 0.7861 | 0.7810 | -0.6% | [-0.0386, +0.0283] | equal |
| `ds_mini` | opend4rt vs flow3r | epe_clip | static | 0.0613 | 0.0678 | +10.6% | [-0.0021, +0.0151] | uncertain |
| `ds_mini` | opend4rt vs flow3r | epe_frame | static | 0.0617 | 0.0686 | +11.2% | [-0.0014, +0.0155] | uncertain |
| `ds_mini` | opend4rt vs flow3r | apd_clip | static | 0.7817 | 0.7606 | -2.7% | [-0.0558, +0.0146] | uncertain |
| `ds_mini` | opend4rt vs flow3r | epe_clip | moving | 0.0687 | 0.0456 | -33.7% | [-0.0360, -0.0120] | better |
| `ds_mini` | opend4rt vs flow3r | epe_frame | moving | 0.0688 | 0.0461 | -33.1% | [-0.0359, -0.0119] | better |
| `ds_mini` | opend4rt vs flow3r | apd_clip | moving | 0.7728 | 0.8390 | +8.6% | [+0.0282, +0.1039] | better |
| `po_mini` | pi3 vs moge2 | epe_clip | all | 0.1190 | 0.0739 | -37.9% | [-0.0615, -0.0305] | better |
| `po_mini` | pi3 vs moge2 | epe_frame | all | 0.0991 | 0.0752 | -24.1% | [-0.0395, -0.0111] | better |
| `po_mini` | pi3 vs moge2 | apd_clip | all | 0.5734 | 0.7621 | +32.9% | [+0.1587, +0.2197] | better |
| `po_mini` | pi3 vs moge2 | epe_clip | static | 0.1674 | 0.1044 | -37.7% | [-0.0837, -0.0443] | better |
| `po_mini` | pi3 vs moge2 | epe_frame | static | 0.1473 | 0.1070 | -27.3% | [-0.0614, -0.0216] | better |
| `po_mini` | pi3 vs moge2 | apd_clip | static | 0.4872 | 0.7009 | +43.9% | [+0.1760, +0.2509] | better |
| `po_mini` | pi3 vs moge2 | epe_clip | moving | 0.0868 | 0.0645 | -25.7% | [-0.0365, -0.0084] | better |
| `po_mini` | pi3 vs moge2 | epe_frame | moving | 0.0710 | 0.0651 | -8.4% | [-0.0173, +0.0065] | uncertain |
| `po_mini` | pi3 vs moge2 | apd_clip | moving | 0.6181 | 0.7600 | +23.0% | [+0.0971, +0.1863] | better |
| `po_mini` | vggt vs moge2 | epe_clip | all | 0.1190 | 0.0971 | -18.4% | [-0.0366, -0.0085] | better |
| `po_mini` | vggt vs moge2 | epe_frame | all | 0.0991 | 0.0974 | -1.7% | [-0.0161, +0.0111] | uncertain |
| `po_mini` | vggt vs moge2 | apd_clip | all | 0.5734 | 0.5707 | -0.5% | [-0.0324, +0.0268] | uncertain |
| `po_mini` | vggt vs moge2 | epe_clip | static | 0.1674 | 0.1235 | -26.3% | [-0.0643, -0.0247] | better |
| `po_mini` | vggt vs moge2 | epe_frame | static | 0.1473 | 0.1235 | -16.1% | [-0.0463, -0.0029] | better |
| `po_mini` | vggt vs moge2 | apd_clip | static | 0.4872 | 0.4682 | -3.9% | [-0.0476, +0.0097] | uncertain |
| `po_mini` | vggt vs moge2 | epe_clip | moving | 0.0868 | 0.0933 | +7.5% | [-0.0110, +0.0264] | uncertain |
| `po_mini` | vggt vs moge2 | epe_frame | moving | 0.0710 | 0.0934 | +31.6% | [+0.0077, +0.0407] | worse |
| `po_mini` | vggt vs moge2 | apd_clip | moving | 0.6181 | 0.6182 | +0.0% | [-0.0526, +0.0496] | uncertain |
| `po_mini` | flow3r vs moge2 | epe_clip | all | 0.1190 | 0.0442 | -62.9% | [-0.0890, -0.0621] | better |
| `po_mini` | flow3r vs moge2 | epe_frame | all | 0.0991 | 0.0454 | -54.2% | [-0.0684, -0.0408] | better |
| `po_mini` | flow3r vs moge2 | apd_clip | all | 0.5734 | 0.8114 | +41.5% | [+0.2085, +0.2655] | better |
| `po_mini` | flow3r vs moge2 | epe_clip | static | 0.1674 | 0.0514 | -69.3% | [-0.1358, -0.0966] | better |
| `po_mini` | flow3r vs moge2 | epe_frame | static | 0.1473 | 0.0538 | -63.5% | [-0.1151, -0.0728] | better |
| `po_mini` | flow3r vs moge2 | apd_clip | static | 0.4872 | 0.7681 | +57.7% | [+0.2484, +0.3135] | better |
| `po_mini` | flow3r vs moge2 | epe_clip | moving | 0.0868 | 0.0511 | -41.1% | [-0.0485, -0.0241] | better |
| `po_mini` | flow3r vs moge2 | epe_frame | moving | 0.0710 | 0.0516 | -27.4% | [-0.0296, -0.0097] | better |
| `po_mini` | flow3r vs moge2 | apd_clip | moving | 0.6181 | 0.7976 | +29.0% | [+0.1384, +0.2196] | better |
| `po_mini` | opend4rt vs moge2 | epe_clip | all | 0.1190 | 0.0678 | -43.0% | [-0.0659, -0.0382] | better |
| `po_mini` | opend4rt vs moge2 | epe_frame | all | 0.0991 | 0.0685 | -30.9% | [-0.0453, -0.0171] | better |
| `po_mini` | opend4rt vs moge2 | apd_clip | all | 0.5734 | 0.7188 | +25.3% | [+0.1120, +0.1774] | better |
| `po_mini` | opend4rt vs moge2 | epe_clip | static | 0.1674 | 0.0976 | -41.7% | [-0.0937, -0.0471] | better |
| `po_mini` | opend4rt vs moge2 | epe_frame | static | 0.1473 | 0.0993 | -32.6% | [-0.0741, -0.0237] | better |
| `po_mini` | opend4rt vs moge2 | apd_clip | static | 0.4872 | 0.6120 | +25.6% | [+0.0841, +0.1680] | better |
| `po_mini` | opend4rt vs moge2 | epe_clip | moving | 0.0868 | 0.0493 | -43.2% | [-0.0500, -0.0258] | better |
| `po_mini` | opend4rt vs moge2 | epe_frame | moving | 0.0710 | 0.0501 | -29.5% | [-0.0310, -0.0107] | better |
| `po_mini` | opend4rt vs moge2 | apd_clip | moving | 0.6181 | 0.8048 | +30.2% | [+0.1439, +0.2301] | better |
| `po_mini` | vggt vs pi3 | epe_clip | all | 0.0739 | 0.0971 | +31.3% | [+0.0153, +0.0312] | worse |
| `po_mini` | vggt vs pi3 | epe_frame | all | 0.0752 | 0.0974 | +29.5% | [+0.0143, +0.0302] | worse |
| `po_mini` | vggt vs pi3 | apd_clip | all | 0.7621 | 0.5707 | -25.1% | [-0.2177, -0.1643] | worse |
| `po_mini` | vggt vs pi3 | epe_clip | static | 0.1044 | 0.1235 | +18.3% | [+0.0001, +0.0390] | worse |
| `po_mini` | vggt vs pi3 | epe_frame | static | 0.1070 | 0.1235 | +15.4% | [-0.0035, +0.0366] | uncertain |
| `po_mini` | vggt vs pi3 | apd_clip | static | 0.7009 | 0.4682 | -33.2% | [-0.2719, -0.1907] | worse |
| `po_mini` | vggt vs pi3 | epe_clip | moving | 0.0645 | 0.0933 | +44.7% | [+0.0219, +0.0371] | worse |
| `po_mini` | vggt vs pi3 | epe_frame | moving | 0.0651 | 0.0934 | +43.6% | [+0.0215, +0.0366] | worse |
| `po_mini` | vggt vs pi3 | apd_clip | moving | 0.7600 | 0.6182 | -18.7% | [-0.1661, -0.1182] | worse |
| `po_mini` | flow3r vs pi3 | epe_clip | all | 0.0739 | 0.0442 | -40.3% | [-0.0388, -0.0212] | better |
| `po_mini` | flow3r vs pi3 | epe_frame | all | 0.0752 | 0.0454 | -39.6% | [-0.0387, -0.0214] | better |
| `po_mini` | flow3r vs pi3 | apd_clip | all | 0.7621 | 0.8114 | +6.5% | [+0.0291, +0.0704] | better |
| `po_mini` | flow3r vs pi3 | epe_clip | static | 0.1044 | 0.0514 | -50.8% | [-0.0703, -0.0363] | better |
| `po_mini` | flow3r vs pi3 | epe_frame | static | 0.1070 | 0.0538 | -49.8% | [-0.0704, -0.0364] | better |
| `po_mini` | flow3r vs pi3 | apd_clip | static | 0.7009 | 0.7681 | +9.6% | [+0.0398, +0.0974] | better |
| `po_mini` | flow3r vs pi3 | epe_clip | moving | 0.0645 | 0.0511 | -20.6% | [-0.0181, -0.0088] | better |
| `po_mini` | flow3r vs pi3 | epe_frame | moving | 0.0651 | 0.0516 | -20.7% | [-0.0184, -0.0089] | better |
| `po_mini` | flow3r vs pi3 | apd_clip | moving | 0.7600 | 0.7976 | +5.0% | [+0.0197, +0.0553] | uncertain |
| `po_mini` | opend4rt vs pi3 | epe_clip | all | 0.0739 | 0.0678 | -8.3% | [-0.0183, +0.0054] | uncertain |
| `po_mini` | opend4rt vs pi3 | epe_frame | all | 0.0752 | 0.0685 | -9.0% | [-0.0189, +0.0049] | uncertain |
| `po_mini` | opend4rt vs pi3 | apd_clip | all | 0.7621 | 0.7188 | -5.7% | [-0.0795, -0.0064] | worse |
| `po_mini` | opend4rt vs pi3 | epe_clip | static | 0.1044 | 0.0976 | -6.4% | [-0.0307, +0.0166] | uncertain |
| `po_mini` | opend4rt vs pi3 | epe_frame | static | 0.1070 | 0.0993 | -7.3% | [-0.0318, +0.0153] | uncertain |
| `po_mini` | opend4rt vs pi3 | apd_clip | static | 0.7009 | 0.6120 | -12.7% | [-0.1392, -0.0366] | worse |
| `po_mini` | opend4rt vs pi3 | epe_clip | moving | 0.0645 | 0.0493 | -23.6% | [-0.0225, -0.0091] | better |
| `po_mini` | opend4rt vs pi3 | epe_frame | moving | 0.0651 | 0.0501 | -23.0% | [-0.0222, -0.0086] | better |
| `po_mini` | opend4rt vs pi3 | apd_clip | moving | 0.7600 | 0.8048 | +5.9% | [+0.0153, +0.0789] | better |
| `po_mini` | flow3r vs vggt | epe_clip | all | 0.0971 | 0.0442 | -54.5% | [-0.0585, -0.0473] | better |
| `po_mini` | flow3r vs vggt | epe_frame | all | 0.0974 | 0.0454 | -53.4% | [-0.0575, -0.0463] | better |
| `po_mini` | flow3r vs vggt | apd_clip | all | 0.5707 | 0.8114 | +42.2% | [+0.2153, +0.2649] | better |
| `po_mini` | flow3r vs vggt | epe_clip | static | 0.1235 | 0.0514 | -58.4% | [-0.0825, -0.0621] | better |
| `po_mini` | flow3r vs vggt | epe_frame | static | 0.1235 | 0.0538 | -56.5% | [-0.0802, -0.0592] | better |
| `po_mini` | flow3r vs vggt | apd_clip | static | 0.4682 | 0.7681 | +64.0% | [+0.2661, +0.3312] | better |
| `po_mini` | flow3r vs vggt | epe_clip | moving | 0.0933 | 0.0511 | -45.2% | [-0.0534, -0.0332] | better |
| `po_mini` | flow3r vs vggt | epe_frame | moving | 0.0934 | 0.0516 | -44.8% | [-0.0531, -0.0331] | better |
| `po_mini` | flow3r vs vggt | apd_clip | moving | 0.6182 | 0.7976 | +29.0% | [+0.1497, +0.2103] | better |
| `po_mini` | opend4rt vs vggt | epe_clip | all | 0.0971 | 0.0678 | -30.2% | [-0.0359, -0.0228] | better |
| `po_mini` | opend4rt vs vggt | epe_frame | all | 0.0974 | 0.0685 | -29.7% | [-0.0355, -0.0223] | better |
| `po_mini` | opend4rt vs vggt | apd_clip | all | 0.5707 | 0.7188 | +26.0% | [+0.1179, +0.1802] | better |
| `po_mini` | opend4rt vs vggt | epe_clip | static | 0.1235 | 0.0976 | -20.9% | [-0.0368, -0.0152] | better |
| `po_mini` | opend4rt vs vggt | epe_frame | static | 0.1235 | 0.0993 | -19.6% | [-0.0351, -0.0136] | better |
| `po_mini` | opend4rt vs vggt | apd_clip | static | 0.4682 | 0.6120 | +30.7% | [+0.1071, +0.1811] | better |
| `po_mini` | opend4rt vs vggt | epe_clip | moving | 0.0933 | 0.0493 | -47.2% | [-0.0577, -0.0345] | better |
| `po_mini` | opend4rt vs vggt | epe_frame | moving | 0.0934 | 0.0501 | -46.4% | [-0.0569, -0.0333] | better |
| `po_mini` | opend4rt vs vggt | apd_clip | moving | 0.6182 | 0.8048 | +30.2% | [+0.1522, +0.2267] | better |
| `po_mini` | opend4rt vs flow3r | epe_clip | all | 0.0442 | 0.0678 | +53.5% | [+0.0178, +0.0293] | worse |
| `po_mini` | opend4rt vs flow3r | epe_frame | all | 0.0454 | 0.0685 | +50.8% | [+0.0176, +0.0286] | worse |
| `po_mini` | opend4rt vs flow3r | apd_clip | all | 0.8114 | 0.7188 | -11.4% | [-0.1210, -0.0628] | worse |
| `po_mini` | opend4rt vs flow3r | epe_clip | static | 0.0514 | 0.0976 | +90.1% | [+0.0349, +0.0596] | worse |
| `po_mini` | opend4rt vs flow3r | epe_frame | static | 0.0538 | 0.0993 | +84.6% | [+0.0353, +0.0583] | worse |
| `po_mini` | opend4rt vs flow3r | apd_clip | static | 0.7681 | 0.6120 | -20.3% | [-0.1963, -0.1133] | worse |
| `po_mini` | opend4rt vs flow3r | epe_clip | moving | 0.0511 | 0.0493 | -3.7% | [-0.0078, +0.0042] | uncertain |
| `po_mini` | opend4rt vs flow3r | epe_frame | moving | 0.0516 | 0.0501 | -2.9% | [-0.0073, +0.0046] | uncertain |
| `po_mini` | opend4rt vs flow3r | apd_clip | moving | 0.7976 | 0.8048 | +0.9% | [-0.0179, +0.0339] | equal |
| `pstudio_mini` | pi3 vs moge2 | epe_clip | all | 0.0890 | 0.1176 | +32.2% | [+0.0117, +0.0458] | worse |
| `pstudio_mini` | pi3 vs moge2 | epe_frame | all | 0.0664 | 0.1161 | +74.9% | [+0.0357, +0.0647] | worse |
| `pstudio_mini` | pi3 vs moge2 | apd_clip | all | 0.7098 | 0.6365 | -10.3% | [-0.1257, -0.0213] | worse |
| `pstudio_mini` | pi3 vs moge2 | epe_clip | static | 0.1906 | 0.2122 | +11.3% | [-0.0167, +0.0634] | uncertain |
| `pstudio_mini` | pi3 vs moge2 | epe_frame | static | 0.1710 | 0.2096 | +22.6% | [-0.0106, +0.0774] | uncertain |
| `pstudio_mini` | pi3 vs moge2 | apd_clip | static | 0.4990 | 0.4329 | -13.2% | [-0.1515, +0.0450] | uncertain |
| `pstudio_mini` | pi3 vs moge2 | epe_clip | moving | 0.0881 | 0.1174 | +33.2% | [+0.0123, +0.0466] | worse |
| `pstudio_mini` | pi3 vs moge2 | epe_frame | moving | 0.0658 | 0.1159 | +76.1% | [+0.0360, +0.0649] | worse |
| `pstudio_mini` | pi3 vs moge2 | apd_clip | moving | 0.7122 | 0.6368 | -10.6% | [-0.1273, -0.0224] | worse |
| `pstudio_mini` | vggt vs moge2 | epe_clip | all | 0.0890 | 0.1002 | +12.7% | [-0.0076, +0.0328] | uncertain |
| `pstudio_mini` | vggt vs moge2 | epe_frame | all | 0.0664 | 0.0965 | +45.4% | [+0.0123, +0.0505] | worse |
| `pstudio_mini` | vggt vs moge2 | apd_clip | all | 0.7098 | 0.6808 | -4.1% | [-0.0796, +0.0219] | uncertain |
| `pstudio_mini` | vggt vs moge2 | epe_clip | static | 0.1906 | 0.1633 | -14.3% | [-0.1124, +0.0491] | uncertain |
| `pstudio_mini` | vggt vs moge2 | epe_frame | static | 0.1710 | 0.1610 | -5.9% | [-0.1013, +0.0683] | uncertain |
| `pstudio_mini` | vggt vs moge2 | apd_clip | static | 0.4990 | 0.5099 | +2.2% | [-0.1554, +0.1674] | uncertain |
| `pstudio_mini` | vggt vs moge2 | epe_clip | moving | 0.0881 | 0.0988 | +12.2% | [-0.0082, +0.0316] | uncertain |
| `pstudio_mini` | vggt vs moge2 | epe_frame | moving | 0.0658 | 0.0948 | +44.1% | [+0.0111, +0.0489] | worse |
| `pstudio_mini` | vggt vs moge2 | apd_clip | moving | 0.7122 | 0.6840 | -4.0% | [-0.0774, +0.0212] | uncertain |
| `pstudio_mini` | flow3r vs moge2 | epe_clip | all | 0.0890 | 0.0881 | -1.0% | [-0.0130, +0.0123] | uncertain |
| `pstudio_mini` | flow3r vs moge2 | epe_frame | all | 0.0664 | 0.0841 | +26.8% | [+0.0080, +0.0285] | worse |
| `pstudio_mini` | flow3r vs moge2 | apd_clip | all | 0.7098 | 0.7282 | +2.6% | [-0.0196, +0.0564] | uncertain |
| `pstudio_mini` | flow3r vs moge2 | epe_clip | static | 0.1906 | 0.1688 | -11.4% | [-0.0452, -0.0005] | better |
| `pstudio_mini` | flow3r vs moge2 | epe_frame | static | 0.1710 | 0.1668 | -2.4% | [-0.0338, +0.0232] | uncertain |
| `pstudio_mini` | flow3r vs moge2 | apd_clip | static | 0.4990 | 0.5487 | +10.0% | [-0.0193, +0.1438] | uncertain |
| `pstudio_mini` | flow3r vs moge2 | epe_clip | moving | 0.0881 | 0.0877 | -0.5% | [-0.0125, +0.0126] | uncertain |
| `pstudio_mini` | flow3r vs moge2 | epe_frame | moving | 0.0658 | 0.0835 | +26.9% | [+0.0080, +0.0285] | worse |
| `pstudio_mini` | flow3r vs moge2 | apd_clip | moving | 0.7122 | 0.7282 | +2.2% | [-0.0220, +0.0539] | uncertain |
| `pstudio_mini` | opend4rt vs moge2 | epe_clip | all | 0.0890 | 0.0546 | -38.6% | [-0.0470, -0.0229] | better |
| `pstudio_mini` | opend4rt vs moge2 | epe_frame | all | 0.0664 | 0.0533 | -19.6% | [-0.0247, -0.0023] | better |
| `pstudio_mini` | opend4rt vs moge2 | apd_clip | all | 0.7098 | 0.8285 | +16.7% | [+0.0820, +0.1561] | better |
| `pstudio_mini` | opend4rt vs moge2 | epe_clip | static | 0.1906 | 0.2800 | +46.9% | [+0.0418, +0.1338] | worse |
| `pstudio_mini` | opend4rt vs moge2 | epe_frame | static | 0.1710 | 0.2693 | +57.5% | [+0.0481, +0.1452] | worse |
| `pstudio_mini` | opend4rt vs moge2 | apd_clip | static | 0.4990 | 0.3578 | -28.3% | [-0.2343, -0.0384] | worse |
| `pstudio_mini` | opend4rt vs moge2 | epe_clip | moving | 0.0881 | 0.0486 | -44.8% | [-0.0521, -0.0288] | better |
| `pstudio_mini` | opend4rt vs moge2 | epe_frame | moving | 0.0658 | 0.0490 | -25.5% | [-0.0282, -0.0059] | better |
| `pstudio_mini` | opend4rt vs moge2 | apd_clip | moving | 0.7122 | 0.8458 | +18.8% | [+0.0980, +0.1715] | better |
| `pstudio_mini` | vggt vs pi3 | epe_clip | all | 0.1176 | 0.1002 | -14.8% | [-0.0379, +0.0035] | uncertain |
| `pstudio_mini` | vggt vs pi3 | epe_frame | all | 0.1161 | 0.0965 | -16.9% | [-0.0399, +0.0013] | uncertain |
| `pstudio_mini` | vggt vs pi3 | apd_clip | all | 0.6365 | 0.6808 | +7.0% | [-0.0250, +0.1133] | uncertain |
| `pstudio_mini` | vggt vs pi3 | epe_clip | static | 0.2122 | 0.1633 | -23.0% | [-0.1671, +0.0427] | uncertain |
| `pstudio_mini` | vggt vs pi3 | epe_frame | static | 0.2096 | 0.1610 | -23.2% | [-0.1565, +0.0332] | uncertain |
| `pstudio_mini` | vggt vs pi3 | apd_clip | static | 0.4329 | 0.5099 | +17.8% | [-0.1155, +0.2763] | uncertain |
| `pstudio_mini` | vggt vs pi3 | epe_clip | moving | 0.1174 | 0.0988 | -15.8% | [-0.0387, +0.0023] | uncertain |
| `pstudio_mini` | vggt vs pi3 | epe_frame | moving | 0.1159 | 0.0948 | -18.2% | [-0.0413, -0.0001] | better |
| `pstudio_mini` | vggt vs pi3 | apd_clip | moving | 0.6368 | 0.6840 | +7.4% | [-0.0206, +0.1142] | uncertain |
| `pstudio_mini` | flow3r vs pi3 | epe_clip | all | 0.1176 | 0.0881 | -25.1% | [-0.0406, -0.0190] | better |
| `pstudio_mini` | flow3r vs pi3 | epe_frame | all | 0.1161 | 0.0841 | -27.5% | [-0.0431, -0.0216] | better |
| `pstudio_mini` | flow3r vs pi3 | apd_clip | all | 0.6365 | 0.7282 | +14.4% | [+0.0620, +0.1212] | better |
| `pstudio_mini` | flow3r vs pi3 | epe_clip | static | 0.2122 | 0.1688 | -20.4% | [-0.0960, -0.0026] | better |
| `pstudio_mini` | flow3r vs pi3 | epe_frame | static | 0.2096 | 0.1668 | -20.4% | [-0.0979, +0.0028] | uncertain |
| `pstudio_mini` | flow3r vs pi3 | apd_clip | static | 0.4329 | 0.5487 | +26.8% | [+0.0564, +0.1687] | better |
| `pstudio_mini` | flow3r vs pi3 | epe_clip | moving | 0.1174 | 0.0877 | -25.3% | [-0.0411, -0.0189] | better |
| `pstudio_mini` | flow3r vs pi3 | epe_frame | moving | 0.1159 | 0.0835 | -27.9% | [-0.0438, -0.0218] | better |
| `pstudio_mini` | flow3r vs pi3 | apd_clip | moving | 0.6368 | 0.7282 | +14.4% | [+0.0610, +0.1217] | better |
| `pstudio_mini` | opend4rt vs pi3 | epe_clip | all | 0.1176 | 0.0546 | -53.5% | [-0.0844, -0.0436] | better |
| `pstudio_mini` | opend4rt vs pi3 | epe_frame | all | 0.1161 | 0.0533 | -54.1% | [-0.0835, -0.0435] | better |
| `pstudio_mini` | opend4rt vs pi3 | apd_clip | all | 0.6365 | 0.8285 | +30.2% | [+0.1374, +0.2473] | better |
| `pstudio_mini` | opend4rt vs pi3 | epe_clip | static | 0.2122 | 0.2800 | +32.0% | [+0.0144, +0.1234] | worse |
| `pstudio_mini` | opend4rt vs pi3 | epe_frame | static | 0.2096 | 0.2693 | +28.5% | [+0.0089, +0.1148] | worse |
| `pstudio_mini` | opend4rt vs pi3 | apd_clip | static | 0.4329 | 0.3578 | -17.3% | [-0.1944, +0.0513] | uncertain |
| `pstudio_mini` | opend4rt vs pi3 | epe_clip | moving | 0.1174 | 0.0486 | -58.6% | [-0.0908, -0.0490] | better |
| `pstudio_mini` | opend4rt vs pi3 | epe_frame | moving | 0.1159 | 0.0490 | -57.7% | [-0.0878, -0.0470] | better |
| `pstudio_mini` | opend4rt vs pi3 | apd_clip | moving | 0.6368 | 0.8458 | +32.8% | [+0.1520, +0.2664] | better |
| `pstudio_mini` | flow3r vs vggt | epe_clip | all | 0.1002 | 0.0881 | -12.1% | [-0.0305, +0.0053] | uncertain |
| `pstudio_mini` | flow3r vs vggt | epe_frame | all | 0.0965 | 0.0841 | -12.8% | [-0.0306, +0.0052] | uncertain |
| `pstudio_mini` | flow3r vs vggt | apd_clip | all | 0.6808 | 0.7282 | +7.0% | [-0.0105, +0.1061] | uncertain |
| `pstudio_mini` | flow3r vs vggt | epe_clip | static | 0.1633 | 0.1688 | +3.4% | [-0.0691, +0.0869] | uncertain |
| `pstudio_mini` | flow3r vs vggt | epe_frame | static | 0.1610 | 0.1668 | +3.6% | [-0.0633, +0.0760] | uncertain |
| `pstudio_mini` | flow3r vs vggt | apd_clip | static | 0.5099 | 0.5487 | +7.6% | [-0.1497, +0.2264] | uncertain |
| `pstudio_mini` | flow3r vs vggt | epe_clip | moving | 0.0988 | 0.0877 | -11.3% | [-0.0294, +0.0057] | uncertain |
| `pstudio_mini` | flow3r vs vggt | epe_frame | moving | 0.0948 | 0.0835 | -11.9% | [-0.0294, +0.0060] | uncertain |
| `pstudio_mini` | flow3r vs vggt | apd_clip | moving | 0.6840 | 0.7282 | +6.5% | [-0.0132, +0.1016] | uncertain |
| `pstudio_mini` | opend4rt vs vggt | epe_clip | all | 0.1002 | 0.0546 | -45.5% | [-0.0663, -0.0269] | better |
| `pstudio_mini` | opend4rt vs vggt | epe_frame | all | 0.0965 | 0.0533 | -44.8% | [-0.0637, -0.0249] | better |
| `pstudio_mini` | opend4rt vs vggt | apd_clip | all | 0.6808 | 0.8285 | +21.7% | [+0.0959, +0.1914] | better |
| `pstudio_mini` | opend4rt vs vggt | epe_clip | static | 0.1633 | 0.2800 | +71.5% | [+0.0237, +0.2195] | worse |
| `pstudio_mini` | opend4rt vs vggt | epe_frame | static | 0.1610 | 0.2693 | +67.3% | [+0.0136, +0.2133] | worse |
| `pstudio_mini` | opend4rt vs vggt | apd_clip | static | 0.5099 | 0.3578 | -29.8% | [-0.3287, +0.0295] | uncertain |
| `pstudio_mini` | opend4rt vs vggt | epe_clip | moving | 0.0988 | 0.0486 | -50.8% | [-0.0699, -0.0328] | better |
| `pstudio_mini` | opend4rt vs vggt | epe_frame | moving | 0.0948 | 0.0490 | -48.3% | [-0.0662, -0.0281] | better |
| `pstudio_mini` | opend4rt vs vggt | apd_clip | moving | 0.6840 | 0.8458 | +23.7% | [+0.1191, +0.2005] | better |
| `pstudio_mini` | opend4rt vs flow3r | epe_clip | all | 0.0881 | 0.0546 | -38.0% | [-0.0510, -0.0181] | better |
| `pstudio_mini` | opend4rt vs flow3r | epe_frame | all | 0.0841 | 0.0533 | -36.6% | [-0.0472, -0.0162] | better |
| `pstudio_mini` | opend4rt vs flow3r | apd_clip | all | 0.7282 | 0.8285 | +13.8% | [+0.0540, +0.1496] | better |
| `pstudio_mini` | opend4rt vs flow3r | epe_clip | static | 0.1688 | 0.2800 | +65.9% | [+0.0516, +0.1677] | worse |
| `pstudio_mini` | opend4rt vs flow3r | epe_frame | static | 0.1668 | 0.2693 | +61.5% | [+0.0409, +0.1665] | worse |
| `pstudio_mini` | opend4rt vs flow3r | apd_clip | static | 0.5487 | 0.3578 | -34.8% | [-0.2870, -0.0793] | worse |
| `pstudio_mini` | opend4rt vs flow3r | epe_clip | moving | 0.0877 | 0.0486 | -44.5% | [-0.0563, -0.0239] | better |
| `pstudio_mini` | opend4rt vs flow3r | epe_frame | moving | 0.0835 | 0.0490 | -41.3% | [-0.0508, -0.0197] | better |
| `pstudio_mini` | opend4rt vs flow3r | apd_clip | moving | 0.7282 | 0.8458 | +16.2% | [+0.0701, +0.1658] | better |
