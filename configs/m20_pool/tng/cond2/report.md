# M20 D1 freeze rule, condition 2 (dev-H, 512 m windows of the 21 reference units)

W1 to the real town-level distribution (lower = closer); real n per group: 0-5 14, 5-10 19, 10-30 21, >30 20

| Run | share_gt15@10-30 | contour_index@10-30 | share_gt15@>30 | contour_index@>30 | dens 0-5 (z_sd) | dens 5-10 (z_sd) |
|---|---|---|---|---|---|---|
| TNg32_s0 | 0.0461 | 0.0320 | 0.0896 | 0.0739 | 8.20 (-1.50) | 9.33 (-1.18) |
| TNg32_s1 | 0.0375 | 0.0241 | 0.0955 | 0.0824 | 9.64 (-1.14) | 11.12 (-0.83) |
| TNg32_s2 | 0.0497 | 0.0356 | 0.0958 | 0.0823 | 8.78 (-1.35) | 10.24 (-1.00) |
| TNgH_s0 | 0.0840 | 0.0663 | 0.1434 | 0.1137 | 8.67 (-1.38) | 8.99 (-1.24) |
| TNgH_s1 | 0.0744 | 0.0592 | 0.1422 | 0.1129 | 8.57 (-1.41) | 8.69 (-1.30) |
| TNgH_s2 | 0.0788 | 0.0598 | 0.1354 | 0.1048 | 9.07 (-1.28) | 10.14 (-1.02) |
| TNgR_s0 | 0.0854 | 0.0569 | 0.1049 | 0.0934 | 8.75 (-1.36) | 10.13 (-1.02) |
| TNgR_s1 | 0.0712 | 0.0388 | 0.1153 | 0.0919 | 7.90 (-1.57) | 8.56 (-1.33) |
| TNgR_s2 | 0.0755 | 0.0461 | 0.1446 | 0.1279 | 6.48 (-1.93) | 7.18 (-1.59) |

Real: share_gt15@10-30 median 0.179; contour_index@10-30 median 0.465; share_gt15@>30 median 0.305; contour_index@>30 median 0.305; density 0-5 mean 14.20 sd 4.00, 5-10 mean 15.40 sd 5.15

* seed 0: closer {'share_gt15@10-30': False, 'contour_index@10-30': False, 'share_gt15@>30': False, 'contour_index@>30': False}, flat within 1 SD {'0-5': False, '5-10': False} -> fail
* seed 1: closer {'share_gt15@10-30': False, 'contour_index@10-30': False, 'share_gt15@>30': False, 'contour_index@>30': False}, flat within 1 SD {'0-5': False, '5-10': False} -> fail
* seed 2: closer {'share_gt15@10-30': False, 'contour_index@10-30': False, 'share_gt15@>30': False, 'contour_index@>30': False}, flat within 1 SD {'0-5': False, '5-10': False} -> fail

Condition 2 NOT MET (0 of 3 seeds).
