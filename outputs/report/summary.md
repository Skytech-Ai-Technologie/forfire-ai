# ForFire experiment report

Generated automatically from saved metric files. Every number below is copied from a file in `outputs/`; nothing is typed by hand.

Model outputs are predictions that require human verification.

## Full test set

| Model | N | Accuracy (95% CI) | Macro-F1 (95% CI) | Invalid outputs | Fire recall (95% CI) | Fire FPR (95% CI) | Smoke recall (95% CI) | Smoke FPR (95% CI) | Fire boxes P/R @IoU0.5 | Smoke boxes P/R @IoU0.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 3130 | 0.438 [0.421, 0.456] | 0.291 [0.273, 0.308] | 1443 | 0.135 [0.112, 0.160] | 0.0300 [0.024, 0.037] | 0.108 [0.093, 0.125] | 0.0224 [0.015, 0.030] | 0.006 / 0.001 | 0.040 / 0.005 |
| full_e1_foldersplit_b8 | 3130 | 0.904 [0.894, 0.914] | 0.834 [0.812, 0.857] | 45 | 0.913 [0.891, 0.933] | 0.0146 [0.010, 0.019] | 0.902 [0.889, 0.917] | 0.0573 [0.047, 0.068] | 0.470 / 0.380 | 0.727 / 0.637 |
| full_e1_native_r8_b8 | 3130 | 0.892 [0.881, 0.903] | 0.824 [0.801, 0.845] | 70 | 0.906 [0.885, 0.927] | 0.0183 [0.013, 0.023] | 0.885 [0.869, 0.900] | 0.0611 [0.050, 0.073] | 0.463 / 0.369 | 0.718 / 0.621 |
| full_e1_native_r8_seed2_b8 | 3130 | 0.898 [0.888, 0.909] | 0.825 [0.803, 0.848] | 44 | 0.916 [0.894, 0.936] | 0.0225 [0.017, 0.028] | 0.904 [0.890, 0.918] | 0.0629 [0.051, 0.075] | 0.449 / 0.367 | 0.713 / 0.631 |
| full_e1_native_r8 | 3130 | 0.892 [0.881, 0.903] | 0.824 [0.802, 0.845] | 67 | 0.905 [0.883, 0.925] | 0.0187 [0.014, 0.024] | 0.887 [0.872, 0.901] | 0.0629 [0.051, 0.075] | 0.461 / 0.365 | 0.715 / 0.619 |
| full_e1_r512_b8 | 3130 | 0.868 [0.856, 0.880] | 0.772 [0.748, 0.794] | 88 | 0.864 [0.837, 0.889] | 0.0171 [0.012, 0.022] | 0.850 [0.832, 0.869] | 0.0642 [0.052, 0.076] | 0.459 / 0.336 | 0.707 / 0.584 |
| full_e1_visionlora_b8 | 3130 | 0.933 [0.924, 0.941] | 0.882 [0.862, 0.899] | 40 | 0.924 [0.905, 0.943] | 0.0129 [0.009, 0.018] | 0.940 [0.928, 0.951] | 0.0355 [0.028, 0.045] | 0.619 / 0.513 | 0.792 / 0.709 |
| full_e1_visionlora_seed2_b8 | 3130 | 0.933 [0.924, 0.941] | 0.885 [0.867, 0.902] | 46 | 0.928 [0.909, 0.948] | 0.0175 [0.013, 0.023] | 0.944 [0.933, 0.956] | 0.0374 [0.029, 0.047] | 0.589 / 0.512 | 0.776 / 0.702 |
| full_e1_visionlora_seed3_b8 | 3130 | 0.914 [0.904, 0.924] | 0.857 [0.837, 0.876] | 74 | 0.879 [0.854, 0.903] | 0.0158 [0.011, 0.021] | 0.930 [0.916, 0.943] | 0.0530 [0.042, 0.064] | 0.599 / 0.495 | 0.767 / 0.695 |
| full_e1_visionlora | 3130 | 0.933 [0.924, 0.941] | 0.879 [0.859, 0.897] | 39 | 0.924 [0.905, 0.944] | 0.0133 [0.009, 0.018] | 0.940 [0.928, 0.951] | 0.0361 [0.028, 0.045] | 0.613 / 0.509 | 0.794 / 0.714 |
| yolo26n_dfire | 3130 | 0.924 [0.914, 0.932] | 0.864 [0.844, 0.882] | 0 | 0.934 n/a | 0.0150 n/a | 0.923 n/a | 0.0293 n/a | 0.661 / 0.654 | 0.746 / 0.746 |
| yolo26n_dfire_tuned | 3130 | 0.927 [0.917, 0.936] | 0.867 [0.847, 0.886] | 0 | 0.950 [0.935, 0.967] | 0.0204 [0.015, 0.027] | 0.951 [0.940, 0.961] | 0.0480 [0.038, 0.058] | 0.541 / 0.721 | 0.648 / 0.785 |

## Leak-free subset

| Model | N | Accuracy (95% CI) | Macro-F1 (95% CI) | Invalid outputs | Fire recall (95% CI) | Fire FPR (95% CI) | Smoke recall (95% CI) | Smoke FPR (95% CI) | Fire boxes P/R @IoU0.5 | Smoke boxes P/R @IoU0.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 2141 | 0.385 [0.364, 0.405] | 0.291 [0.279, 0.304] | 1159 | 0.137 [0.109, 0.166] | 0.0424 [0.033, 0.054] | 0.130 [0.111, 0.149] | 0.0269 [0.018, 0.037] | 0.007 / 0.001 | 0.038 / 0.005 |
| full_e1_foldersplit_b8 | 2141 | 0.912 [0.900, 0.924] | 0.832 [0.803, 0.858] | 45 | 0.913 [0.891, 0.934] | 0.0202 [0.013, 0.027] | 0.925 [0.910, 0.939] | 0.0550 [0.041, 0.071] | 0.450 / 0.360 | 0.756 / 0.659 |
| full_e1_native_r8_b8 | 2141 | 0.896 [0.883, 0.908] | 0.804 [0.773, 0.832] | 64 | 0.903 [0.878, 0.925] | 0.0222 [0.015, 0.030] | 0.906 [0.888, 0.921] | 0.0603 [0.046, 0.077] | 0.446 / 0.345 | 0.745 / 0.641 |
| full_e1_native_r8_seed2_b8 | 2141 | 0.908 [0.896, 0.920] | 0.822 [0.793, 0.850] | 42 | 0.918 [0.895, 0.939] | 0.0261 [0.018, 0.034] | 0.926 [0.911, 0.939] | 0.0582 [0.044, 0.074] | 0.435 / 0.345 | 0.743 / 0.648 |
| full_e1_native_r8 | 2141 | 0.897 [0.884, 0.910] | 0.808 [0.778, 0.836] | 63 | 0.903 [0.877, 0.927] | 0.0228 [0.016, 0.030] | 0.907 [0.890, 0.922] | 0.0603 [0.045, 0.077] | 0.442 / 0.339 | 0.742 / 0.636 |
| full_e1_r512_b8 | 2141 | 0.885 [0.870, 0.897] | 0.787 [0.758, 0.814] | 80 | 0.873 [0.845, 0.899] | 0.0235 [0.016, 0.031] | 0.891 [0.873, 0.907] | 0.0603 [0.046, 0.077] | 0.443 / 0.323 | 0.737 / 0.615 |
| full_e1_visionlora_b8 | 2141 | 0.925 [0.913, 0.936] | 0.853 [0.824, 0.880] | 39 | 0.919 [0.897, 0.940] | 0.0189 [0.012, 0.025] | 0.942 [0.928, 0.955] | 0.0420 [0.030, 0.055] | 0.600 / 0.492 | 0.799 / 0.709 |
| full_e1_visionlora_seed2_b8 | 2141 | 0.921 [0.909, 0.931] | 0.843 [0.813, 0.869] | 45 | 0.921 [0.898, 0.941] | 0.0254 [0.018, 0.033] | 0.946 [0.932, 0.957] | 0.0474 [0.034, 0.061] | 0.574 / 0.493 | 0.786 / 0.701 |
| full_e1_visionlora_seed3_b8 | 2141 | 0.904 [0.892, 0.916] | 0.820 [0.788, 0.848] | 70 | 0.878 [0.852, 0.904] | 0.0228 [0.015, 0.030] | 0.927 [0.912, 0.942] | 0.0593 [0.044, 0.076] | 0.579 / 0.475 | 0.785 / 0.696 |
| full_e1_visionlora | 2141 | 0.923 [0.912, 0.934] | 0.847 [0.818, 0.873] | 39 | 0.919 [0.896, 0.940] | 0.0196 [0.013, 0.026] | 0.942 [0.928, 0.955] | 0.0431 [0.031, 0.057] | 0.594 / 0.487 | 0.801 / 0.714 |
| yolo26n_dfire | 2141 | 0.906 [0.893, 0.918] | 0.827 [0.800, 0.852] | 0 | 0.931 n/a | 0.0202 n/a | 0.916 n/a | 0.0399 n/a | 0.654 / 0.639 | 0.758 / 0.734 |
| yolo26n_dfire_tuned | 2141 | 0.909 [0.897, 0.921] | 0.823 [0.798, 0.850] | 0 | 0.949 [0.931, 0.965] | 0.0280 [0.020, 0.036] | 0.945 [0.932, 0.957] | 0.0657 [0.051, 0.082] | 0.531 / 0.707 | 0.663 / 0.772 |

Scene 'invalid' means the output did not follow the JSON schema and counts as an error.

Box columns are precision / recall of one-to-one matched boxes at IoU 0.5. They are not mAP.

## Confusion matrices (full test set)

**base**

| truth \ predicted | fire_only | smoke_only | fire_and_smoke | neither | invalid |
|---|---|---|---|---|---|
| fire_only | 4 | 0 | 22 | 27 | 91 |
| smoke_only | 0 | 27 | 67 | 182 | 667 |
| fire_and_smoke | 1 | 0 | 71 | 1 | 509 |
| neither | 1 | 10 | 4 | 1270 | 176 |
| invalid | 0 | 0 | 0 | 0 | 0 |

**full_e1_foldersplit_b8**

| truth \ predicted | fire_only | smoke_only | fire_and_smoke | neither | invalid |
|---|---|---|---|---|---|
| fire_only | 72 | 6 | 56 | 7 | 3 |
| smoke_only | 0 | 809 | 34 | 89 | 11 |
| fire_and_smoke | 18 | 16 | 517 | 0 | 31 |
| neither | 1 | 30 | 0 | 1430 | 0 |
| invalid | 0 | 0 | 0 | 0 | 0 |

**full_e1_native_r8_b8**

| truth \ predicted | fire_only | smoke_only | fire_and_smoke | neither | invalid |
|---|---|---|---|---|---|
| fire_only | 71 | 5 | 54 | 6 | 8 |
| smoke_only | 0 | 788 | 37 | 94 | 24 |
| fire_and_smoke | 21 | 12 | 512 | 0 | 37 |
| neither | 1 | 33 | 6 | 1420 | 1 |
| invalid | 0 | 0 | 0 | 0 | 0 |

**full_e1_native_r8_seed2_b8**

| truth \ predicted | fire_only | smoke_only | fire_and_smoke | neither | invalid |
|---|---|---|---|---|---|
| fire_only | 69 | 5 | 57 | 8 | 5 |
| smoke_only | 0 | 802 | 42 | 93 | 6 |
| fire_and_smoke | 16 | 11 | 523 | 0 | 32 |
| neither | 4 | 31 | 8 | 1417 | 1 |
| invalid | 0 | 0 | 0 | 0 | 0 |

**full_e1_native_r8**

| truth \ predicted | fire_only | smoke_only | fire_and_smoke | neither | invalid |
|---|---|---|---|---|---|
| fire_only | 71 | 5 | 55 | 6 | 7 |
| smoke_only | 0 | 791 | 38 | 94 | 20 |
| fire_and_smoke | 20 | 12 | 511 | 0 | 39 |
| neither | 1 | 35 | 6 | 1418 | 1 |
| invalid | 0 | 0 | 0 | 0 | 0 |

**full_e1_r512_b8**

| truth \ predicted | fire_only | smoke_only | fire_and_smoke | neither | invalid |
|---|---|---|---|---|---|
| fire_only | 54 | 4 | 60 | 18 | 8 |
| smoke_only | 0 | 769 | 39 | 111 | 24 |
| fire_and_smoke | 38 | 14 | 475 | 0 | 55 |
| neither | 2 | 39 | 0 | 1419 | 1 |
| invalid | 0 | 0 | 0 | 0 | 0 |

**full_e1_visionlora_b8**

| truth \ predicted | fire_only | smoke_only | fire_and_smoke | neither | invalid |
|---|---|---|---|---|---|
| fire_only | 91 | 5 | 38 | 4 | 6 |
| smoke_only | 0 | 859 | 29 | 42 | 13 |
| fire_and_smoke | 16 | 19 | 526 | 0 | 21 |
| neither | 2 | 14 | 0 | 1445 | 0 |
| invalid | 0 | 0 | 0 | 0 | 0 |

**full_e1_visionlora_seed2_b8**

| truth \ predicted | fire_only | smoke_only | fire_and_smoke | neither | invalid |
|---|---|---|---|---|---|
| fire_only | 89 | 5 | 40 | 2 | 8 |
| smoke_only | 0 | 850 | 39 | 40 | 14 |
| fire_and_smoke | 7 | 13 | 538 | 1 | 23 |
| neither | 3 | 15 | 0 | 1442 | 1 |
| invalid | 0 | 0 | 0 | 0 | 0 |

**full_e1_visionlora_seed3_b8**

| truth \ predicted | fire_only | smoke_only | fire_and_smoke | neither | invalid |
|---|---|---|---|---|---|
| fire_only | 77 | 5 | 44 | 10 | 8 |
| smoke_only | 0 | 853 | 34 | 34 | 22 |
| fire_and_smoke | 6 | 20 | 511 | 2 | 43 |
| neither | 4 | 36 | 0 | 1420 | 1 |
| invalid | 0 | 0 | 0 | 0 | 0 |

**full_e1_visionlora**

| truth \ predicted | fire_only | smoke_only | fire_and_smoke | neither | invalid |
|---|---|---|---|---|---|
| fire_only | 89 | 4 | 40 | 4 | 7 |
| smoke_only | 0 | 859 | 30 | 43 | 11 |
| fire_and_smoke | 16 | 19 | 526 | 0 | 21 |
| neither | 2 | 14 | 0 | 1445 | 0 |
| invalid | 0 | 0 | 0 | 0 | 0 |

**yolo26n_dfire**

| truth \ predicted | fire_only | smoke_only | fire_and_smoke | neither | invalid |
|---|---|---|---|---|---|
| fire_only | 104 | 4 | 33 | 3 | 0 |
| smoke_only | 2 | 845 | 26 | 70 | 0 |
| fire_and_smoke | 42 | 37 | 499 | 4 | 0 |
| neither | 8 | 10 | 0 | 1443 | 0 |
| invalid | 0 | 0 | 0 | 0 | 0 |

**yolo26n_dfire_tuned**

| truth \ predicted | fire_only | smoke_only | fire_and_smoke | neither | invalid |
|---|---|---|---|---|---|
| fire_only | 96 | 4 | 41 | 3 | 0 |
| smoke_only | 1 | 858 | 38 | 46 | 0 |
| fire_and_smoke | 26 | 27 | 527 | 2 | 0 |
| neither | 10 | 32 | 0 | 1419 | 0 |
| invalid | 0 | 0 | 0 | 0 | 0 |

## Training runs

| Run | Steps | Examples | Minutes | First loss | Last loss | Median loss, second half | Peak VRAM (GB) | Trainable params |
|---|---|---|---|---|---|---|---|---|
| pilot_native_01 | 20 | 160 | 2.0 | 0.9858 | 0.5006 | 0.5734 | 4.96 | 8 rank LoRA |
| full_e1_native_r8 | 1837 | 14696 | 106.9 | 0.9519 | 0.2379 | 0.3290 | 4.80 | 8 rank LoRA |
| full_e1_native_r8_seed2 | 1837 | 14696 | 109.7 | 0.4923 | 0.3054 | 0.3248 | 5.08 | 8 rank LoRA |
| full_e1_r512 | 1837 | 14696 | 77.2 | 0.9502 | 0.2496 | 0.3446 | 4.67 | 8 rank LoRA |
| full_e1_foldersplit | 1714 | 13712 | 93.1 | 0.8639 | 0.2980 | 0.3300 | 4.78 | 8 rank LoRA |
| full_e1_visionlora | 1837 | 14696 | 19.6 | 0.9523 | 0.2206 | 0.3112 | 5.08 | 8 rank LoRA |
| full_e1_visionlora_seed2 | 1837 | 14696 | 164.5 | 0.4841 | 0.2872 | 0.3110 | 5.02 | 8 rank LoRA |
| full_e1_visionlora_seed3 | 1837 | 14696 | 162.8 | 0.7112 | 0.2909 | 0.3112 | 5.09 | 8 rank LoRA |
| full_e1_native_r8_retime | 1837 | 14696 | 87.4 | 0.9519 | 0.2362 | 0.3283 | 4.71 | 8 rank LoRA |

## Paired comparisons

A minus B on images both models were run on. 'CI excludes 0' marks differences whose 95% interval does not contain zero.

### full_e1_native_r8_seed2_b8 (A) vs full_e1_native_r8_b8 (B), 3130 images

| Subset | Metric | A - B | 95% CI | CI excludes 0 | A correct only | B correct only | McNemar p |
|---|---|---|---|---|---|---|---|
| all | accuracy | 0.0064 | [0.0003, 0.0128] | yes | 55 | 35 | 0.0446 |
| all | macro_f1 | 0.0013 | [-0.0128, 0.0145] | no | 55 | 35 | 0.0446 |
| all | fire_only_recall | -0.0139 | [-0.0676, 0.0385] | no | 55 | 35 | 0.0446 |
| all | smoke_only_recall | 0.0148 | [0.0051, 0.0254] | yes | 55 | 35 | 0.0446 |
| all | fire_and_smoke_recall | 0.0189 | [-0.0016, 0.0403] | no | 55 | 35 | 0.0446 |
| leak_free | accuracy | 0.0121 | [0.0051, 0.0196] | yes | 43 | 17 | 0.00107 |
| leak_free | macro_f1 | 0.0180 | [0.0048, 0.0324] | yes | 43 | 17 | 0.00107 |
| leak_free | fire_only_recall | 0.0357 | [-0.0125, 0.0899] | no | 43 | 17 | 0.00107 |
| leak_free | smoke_only_recall | 0.0145 | [0.0028, 0.0267] | yes | 43 | 17 | 0.00107 |
| leak_free | fire_and_smoke_recall | 0.0191 | [-0.0019, 0.0399] | no | 43 | 17 | 0.00107 |

### full_e1_native_r8 (A) vs base (B), 3130 images

| Subset | Metric | A - B | 95% CI | CI excludes 0 | A correct only | B correct only | McNemar p |
|---|---|---|---|---|---|---|---|
| all | accuracy | 0.4534 | [0.4348, 0.4706] | yes | 1453 | 34 | 0 |
| all | macro_f1 | 0.5336 | [0.5075, 0.5582] | yes | 1453 | 34 | 0 |
| all | fire_only_recall | 0.4653 | [0.3857, 0.5478] | yes | 1453 | 34 | 0 |
| all | smoke_only_recall | 0.8102 | [0.7833, 0.8355] | yes | 1453 | 34 | 0 |
| all | fire_and_smoke_recall | 0.7560 | [0.7150, 0.7945] | yes | 1453 | 34 | 0 |
| leak_free | accuracy | 0.5124 | [0.4909, 0.5353] | yes | 1113 | 16 | 8.33e-305 |
| leak_free | macro_f1 | 0.5170 | [0.4864, 0.5482] | yes | 1113 | 16 | 8.33e-305 |
| leak_free | fire_only_recall | 0.3810 | [0.2820, 0.4819] | yes | 1113 | 16 | 8.33e-305 |
| leak_free | smoke_only_recall | 0.8261 | [0.7967, 0.8522] | yes | 1113 | 16 | 8.33e-305 |
| leak_free | fire_and_smoke_recall | 0.7533 | [0.7120, 0.7943] | yes | 1113 | 16 | 8.33e-305 |

### full_e1_r512_b8 (A) vs full_e1_native_r8_b8 (B), 3130 images

| Subset | Metric | A - B | 95% CI | CI excludes 0 | A correct only | B correct only | McNemar p |
|---|---|---|---|---|---|---|---|
| all | accuracy | -0.0236 | [-0.0316, -0.0157] | yes | 50 | 124 | 1.93e-08 |
| all | macro_f1 | -0.0521 | [-0.0725, -0.0328] | yes | 50 | 124 | 1.93e-08 |
| all | fire_only_recall | -0.1181 | [-0.1953, -0.0392] | yes | 50 | 124 | 1.93e-08 |
| all | smoke_only_recall | -0.0201 | [-0.0368, -0.0053] | yes | 50 | 124 | 1.93e-08 |
| all | fire_and_smoke_recall | -0.0636 | [-0.0893, -0.0373] | yes | 50 | 124 | 1.93e-08 |
| leak_free | accuracy | -0.0117 | [-0.0206, -0.0023] | yes | 37 | 62 | 0.0154 |
| leak_free | macro_f1 | -0.0168 | [-0.0434, 0.0081] | no | 37 | 62 | 0.0154 |
| leak_free | fire_only_recall | -0.0357 | [-0.1334, 0.0533] | no | 37 | 62 | 0.0154 |
| leak_free | smoke_only_recall | -0.0058 | [-0.0207, 0.0098] | no | 37 | 62 | 0.0154 |
| leak_free | fire_and_smoke_recall | -0.0344 | [-0.0575, -0.0121] | yes | 37 | 62 | 0.0154 |

### full_e1_visionlora_b8 (A) vs base (B), 3130 images

| Subset | Metric | A - B | 95% CI | CI excludes 0 | A correct only | B correct only | McNemar p |
|---|---|---|---|---|---|---|---|
| all | accuracy | 0.4949 | [0.4770, 0.5125] | yes | 1565 | 16 | 0 |
| all | macro_f1 | 0.5912 | [0.5673, 0.6154] | yes | 1565 | 16 | 0 |
| all | fire_only_recall | 0.6042 | [0.5247, 0.6779] | yes | 1565 | 16 | 0 |
| all | smoke_only_recall | 0.8823 | [0.8613, 0.9015] | yes | 1565 | 16 | 0 |
| all | fire_and_smoke_recall | 0.7818 | [0.7444, 0.8180] | yes | 1565 | 16 | 0 |
| leak_free | accuracy | 0.5399 | [0.5184, 0.5624] | yes | 1165 | 9 | 0 |
| leak_free | macro_f1 | 0.5621 | [0.5304, 0.5905] | yes | 1165 | 9 | 0 |
| leak_free | fire_only_recall | 0.5000 | [0.3976, 0.6027] | yes | 1165 | 9 | 0 |
| leak_free | smoke_only_recall | 0.8696 | [0.8445, 0.8930] | yes | 1165 | 9 | 0 |
| leak_free | fire_and_smoke_recall | 0.7801 | [0.7400, 0.8182] | yes | 1165 | 9 | 0 |

### full_e1_visionlora_b8 (A) vs full_e1_native_r8_b8 (B), 3130 images

| Subset | Metric | A - B | 95% CI | CI excludes 0 | A correct only | B correct only | McNemar p |
|---|---|---|---|---|---|---|---|
| all | accuracy | 0.0415 | [0.0323, 0.0514] | yes | 184 | 54 | 8.78e-18 |
| all | macro_f1 | 0.0577 | [0.0364, 0.0783] | yes | 184 | 54 | 8.78e-18 |
| all | fire_only_recall | 0.1389 | [0.0507, 0.2201] | yes | 184 | 54 | 8.78e-18 |
| all | smoke_only_recall | 0.0753 | [0.0559, 0.0958] | yes | 184 | 54 | 8.78e-18 |
| all | fire_and_smoke_recall | 0.0241 | [-0.0017, 0.0504] | no | 184 | 54 | 8.78e-18 |
| leak_free | accuracy | 0.0285 | [0.0177, 0.0397] | yes | 105 | 44 | 6.26e-07 |
| leak_free | macro_f1 | 0.0490 | [0.0179, 0.0762] | yes | 105 | 44 | 6.26e-07 |
| leak_free | fire_only_recall | 0.1310 | [0.0133, 0.2418] | yes | 105 | 44 | 6.26e-07 |
| leak_free | smoke_only_recall | 0.0449 | [0.0246, 0.0667] | yes | 105 | 44 | 6.26e-07 |
| leak_free | fire_and_smoke_recall | 0.0268 | [0.0000, 0.0545] | no | 105 | 44 | 6.26e-07 |

### full_e1_visionlora_b8 (A) vs yolo26n_dfire (B), 3130 images

| Subset | Metric | A - B | 95% CI | CI excludes 0 | A correct only | B correct only | McNemar p |
|---|---|---|---|---|---|---|---|
| all | accuracy | 0.0096 | [-0.0006, 0.0201] | no | 145 | 115 | 0.0719 |
| all | macro_f1 | 0.0179 | [-0.0038, 0.0396] | no | 145 | 115 | 0.0719 |
| all | fire_only_recall | -0.0903 | [-0.1761, -0.0146] | yes | 145 | 115 | 0.0719 |
| all | smoke_only_recall | 0.0148 | [-0.0055, 0.0367] | no | 145 | 115 | 0.0719 |
| all | fire_and_smoke_recall | 0.0464 | [0.0124, 0.0785] | yes | 145 | 115 | 0.0719 |
| leak_free | accuracy | 0.0191 | [0.0056, 0.0322] | yes | 122 | 81 | 0.00487 |
| leak_free | macro_f1 | 0.0264 | [-0.0009, 0.0541] | no | 122 | 81 | 0.00487 |
| leak_free | fire_only_recall | -0.0952 | [-0.2027, 0.0130] | no | 122 | 81 | 0.00487 |
| leak_free | smoke_only_recall | 0.0333 | [0.0073, 0.0601] | yes | 122 | 81 | 0.00487 |
| leak_free | fire_and_smoke_recall | 0.0440 | [0.0093, 0.0784] | yes | 122 | 81 | 0.00487 |

### full_e1_visionlora_b8 (A) vs yolo26n_dfire_tuned (B), 3130 images

| Subset | Metric | A - B | 95% CI | CI excludes 0 | A correct only | B correct only | McNemar p |
|---|---|---|---|---|---|---|---|
| all | accuracy | 0.0067 | [-0.0038, 0.0163] | no | 136 | 115 | 0.207 |
| all | macro_f1 | 0.0145 | [-0.0062, 0.0365] | no | 136 | 115 | 0.207 |
| all | fire_only_recall | -0.0347 | [-0.1141, 0.0444] | no | 136 | 115 | 0.207 |
| all | smoke_only_recall | 0.0011 | [-0.0177, 0.0204] | no | 136 | 115 | 0.207 |
| all | fire_and_smoke_recall | -0.0017 | [-0.0337, 0.0263] | no | 136 | 115 | 0.207 |
| leak_free | accuracy | 0.0159 | [0.0033, 0.0290] | yes | 115 | 81 | 0.0182 |
| leak_free | macro_f1 | 0.0299 | [-0.0005, 0.0593] | no | 115 | 81 | 0.0182 |
| leak_free | fire_only_recall | 0.0000 | [-0.1126, 0.1154] | no | 115 | 81 | 0.0182 |
| leak_free | smoke_only_recall | 0.0217 | [-0.0028, 0.0458] | no | 115 | 81 | 0.0182 |
| leak_free | fire_and_smoke_recall | -0.0038 | [-0.0365, 0.0295] | no | 115 | 81 | 0.0182 |

### full_e1_visionlora_seed2_b8 (A) vs full_e1_visionlora_b8 (B), 3130 images

| Subset | Metric | A - B | 95% CI | CI excludes 0 | A correct only | B correct only | McNemar p |
|---|---|---|---|---|---|---|---|
| all | accuracy | -0.0006 | [-0.0077, 0.0067] | no | 66 | 68 | 0.931 |
| all | macro_f1 | 0.0031 | [-0.0113, 0.0181] | no | 66 | 68 | 0.931 |
| all | fire_only_recall | -0.0139 | [-0.0792, 0.0507] | no | 66 | 68 | 0.931 |
| all | smoke_only_recall | -0.0095 | [-0.0241, 0.0044] | no | 66 | 68 | 0.931 |
| all | fire_and_smoke_recall | 0.0206 | [0.0000, 0.0431] | no | 66 | 68 | 0.931 |
| leak_free | accuracy | -0.0037 | [-0.0121, 0.0051] | no | 44 | 52 | 0.475 |
| leak_free | macro_f1 | -0.0101 | [-0.0341, 0.0126] | no | 44 | 52 | 0.475 |
| leak_free | fire_only_recall | -0.0714 | [-0.1625, 0.0191] | no | 44 | 52 | 0.475 |
| leak_free | smoke_only_recall | -0.0145 | [-0.0305, 0.0014] | no | 44 | 52 | 0.475 |
| leak_free | fire_and_smoke_recall | 0.0191 | [-0.0035, 0.0432] | no | 44 | 52 | 0.475 |

### full_e1_visionlora_seed3_b8 (A) vs full_e1_visionlora_b8 (B), 3130 images

| Subset | Metric | A - B | 95% CI | CI excludes 0 | A correct only | B correct only | McNemar p |
|---|---|---|---|---|---|---|---|
| all | accuracy | -0.0192 | [-0.0272, -0.0109] | yes | 53 | 113 | 3.7e-06 |
| all | macro_f1 | -0.0247 | [-0.0426, -0.0057] | yes | 53 | 113 | 3.7e-06 |
| all | fire_only_recall | -0.0972 | [-0.1644, -0.0192] | yes | 53 | 113 | 3.7e-06 |
| all | smoke_only_recall | -0.0064 | [-0.0199, 0.0065] | no | 53 | 113 | 3.7e-06 |
| all | fire_and_smoke_recall | -0.0258 | [-0.0509, 0.0000] | no | 53 | 113 | 3.7e-06 |
| leak_free | accuracy | -0.0206 | [-0.0304, -0.0103] | yes | 34 | 78 | 3.91e-05 |
| leak_free | macro_f1 | -0.0333 | [-0.0607, -0.0068] | yes | 34 | 78 | 3.91e-05 |
| leak_free | fire_only_recall | -0.1310 | [-0.2329, -0.0311] | yes | 34 | 78 | 3.91e-05 |
| leak_free | smoke_only_recall | -0.0145 | [-0.0300, 0.0014] | no | 34 | 78 | 3.91e-05 |
| leak_free | fire_and_smoke_recall | -0.0287 | [-0.0550, -0.0019] | yes | 34 | 78 | 3.91e-05 |

### full_e1_visionlora (A) vs base (B), 3130 images

| Subset | Metric | A - B | 95% CI | CI excludes 0 | A correct only | B correct only | McNemar p |
|---|---|---|---|---|---|---|---|
| all | accuracy | 0.4942 | [0.4760, 0.5118] | yes | 1563 | 16 | 0 |
| all | macro_f1 | 0.5882 | [0.5638, 0.6130] | yes | 1563 | 16 | 0 |
| all | fire_only_recall | 0.5903 | [0.5101, 0.6644] | yes | 1563 | 16 | 0 |
| all | smoke_only_recall | 0.8823 | [0.8613, 0.9017] | yes | 1563 | 16 | 0 |
| all | fire_and_smoke_recall | 0.7818 | [0.7447, 0.8172] | yes | 1563 | 16 | 0 |
| leak_free | accuracy | 0.5385 | [0.5170, 0.5600] | yes | 1162 | 9 | 0 |
| leak_free | macro_f1 | 0.5562 | [0.5244, 0.5846] | yes | 1162 | 9 | 0 |
| leak_free | fire_only_recall | 0.4762 | [0.3718, 0.5789] | yes | 1162 | 9 | 0 |
| leak_free | smoke_only_recall | 0.8681 | [0.8434, 0.8910] | yes | 1162 | 9 | 0 |
| leak_free | fire_and_smoke_recall | 0.7801 | [0.7411, 0.8165] | yes | 1162 | 9 | 0 |

### full_e1_visionlora (A) vs full_e1_native_r8 (B), 3130 images

| Subset | Metric | A - B | 95% CI | CI excludes 0 | A correct only | B correct only | McNemar p |
|---|---|---|---|---|---|---|---|
| all | accuracy | 0.0409 | [0.0316, 0.0502] | yes | 184 | 56 | 4.15e-17 |
| all | macro_f1 | 0.0546 | [0.0341, 0.0755] | yes | 184 | 56 | 4.15e-17 |
| all | fire_only_recall | 0.1250 | [0.0413, 0.2109] | yes | 184 | 56 | 4.15e-17 |
| all | smoke_only_recall | 0.0721 | [0.0529, 0.0918] | yes | 184 | 56 | 4.15e-17 |
| all | fire_and_smoke_recall | 0.0258 | [0.0000, 0.0515] | no | 184 | 56 | 4.15e-17 |
| leak_free | accuracy | 0.0262 | [0.0154, 0.0374] | yes | 102 | 46 | 4.81e-06 |
| leak_free | macro_f1 | 0.0392 | [0.0089, 0.0674] | yes | 102 | 46 | 4.81e-06 |
| leak_free | fire_only_recall | 0.0952 | [-0.0227, 0.2055] | no | 102 | 46 | 4.81e-06 |
| leak_free | smoke_only_recall | 0.0420 | [0.0229, 0.0622] | yes | 102 | 46 | 4.81e-06 |
| leak_free | fire_and_smoke_recall | 0.0268 | [0.0000, 0.0545] | no | 102 | 46 | 4.81e-06 |

### full_e1_visionlora (A) vs full_e1_visionlora_b8 (B), 3130 images

| Subset | Metric | A - B | 95% CI | CI excludes 0 | A correct only | B correct only | McNemar p |
|---|---|---|---|---|---|---|---|
| all | accuracy | -0.0006 | [-0.0032, 0.0019] | no | 7 | 9 | 0.804 |
| all | macro_f1 | -0.0031 | [-0.0074, 0.0004] | no | 7 | 9 | 0.804 |
| all | fire_only_recall | -0.0139 | [-0.0352, 0.0000] | no | 7 | 9 | 0.804 |
| all | smoke_only_recall | 0.0000 | [-0.0055, 0.0056] | no | 7 | 9 | 0.804 |
| all | fire_and_smoke_recall | 0.0000 | [-0.0085, 0.0086] | no | 7 | 9 | 0.804 |
| leak_free | accuracy | -0.0014 | [-0.0051, 0.0019] | no | 6 | 9 | 0.607 |
| leak_free | macro_f1 | -0.0059 | [-0.0139, 0.0002] | no | 6 | 9 | 0.607 |
| leak_free | fire_only_recall | -0.0238 | [-0.0588, 0.0000] | no | 6 | 9 | 0.607 |
| leak_free | smoke_only_recall | -0.0014 | [-0.0097, 0.0059] | no | 6 | 9 | 0.607 |
| leak_free | fire_and_smoke_recall | 0.0000 | [-0.0095, 0.0096] | no | 6 | 9 | 0.607 |

### full_e1_visionlora (A) vs yolo26n_dfire (B), 3130 images

| Subset | Metric | A - B | 95% CI | CI excludes 0 | A correct only | B correct only | McNemar p |
|---|---|---|---|---|---|---|---|
| all | accuracy | 0.0089 | [-0.0010, 0.0195] | no | 143 | 115 | 0.0926 |
| all | macro_f1 | 0.0148 | [-0.0069, 0.0368] | no | 143 | 115 | 0.0926 |
| all | fire_only_recall | -0.1042 | [-0.1896, -0.0300] | yes | 143 | 115 | 0.0926 |
| all | smoke_only_recall | 0.0148 | [-0.0061, 0.0357] | no | 143 | 115 | 0.0926 |
| all | fire_and_smoke_recall | 0.0464 | [0.0133, 0.0802] | yes | 143 | 115 | 0.0926 |
| leak_free | accuracy | 0.0177 | [0.0047, 0.0299] | yes | 120 | 82 | 0.00907 |
| leak_free | macro_f1 | 0.0206 | [-0.0077, 0.0488] | no | 120 | 82 | 0.00907 |
| leak_free | fire_only_recall | -0.1190 | [-0.2267, -0.0118] | yes | 120 | 82 | 0.00907 |
| leak_free | smoke_only_recall | 0.0319 | [0.0057, 0.0582] | yes | 120 | 82 | 0.00907 |
| leak_free | fire_and_smoke_recall | 0.0440 | [0.0093, 0.0775] | yes | 120 | 82 | 0.00907 |

### full_e1_visionlora (A) vs yolo26n_dfire_tuned (B), 3130 images

| Subset | Metric | A - B | 95% CI | CI excludes 0 | A correct only | B correct only | McNemar p |
|---|---|---|---|---|---|---|---|
| all | accuracy | 0.0061 | [-0.0045, 0.0160] | no | 134 | 115 | 0.254 |
| all | macro_f1 | 0.0115 | [-0.0098, 0.0340] | no | 134 | 115 | 0.254 |
| all | fire_only_recall | -0.0486 | [-0.1278, 0.0297] | no | 134 | 115 | 0.254 |
| all | smoke_only_recall | 0.0011 | [-0.0173, 0.0202] | no | 134 | 115 | 0.254 |
| all | fire_and_smoke_recall | -0.0017 | [-0.0315, 0.0271] | no | 134 | 115 | 0.254 |
| leak_free | accuracy | 0.0145 | [0.0014, 0.0276] | yes | 113 | 82 | 0.0314 |
| leak_free | macro_f1 | 0.0241 | [-0.0064, 0.0535] | no | 113 | 82 | 0.0314 |
| leak_free | fire_only_recall | -0.0238 | [-0.1352, 0.0875] | no | 113 | 82 | 0.0314 |
| leak_free | smoke_only_recall | 0.0203 | [-0.0042, 0.0441] | no | 113 | 82 | 0.0314 |
| leak_free | fire_and_smoke_recall | -0.0038 | [-0.0359, 0.0291] | no | 113 | 82 | 0.0314 |

### yolo26n_dfire_tuned (A) vs full_e1_native_r8_b8 (B), 3130 images

| Subset | Metric | A - B | 95% CI | CI excludes 0 | A correct only | B correct only | McNemar p |
|---|---|---|---|---|---|---|---|
| all | accuracy | 0.0348 | [0.0233, 0.0466] | yes | 234 | 125 | 9.3e-09 |
| all | macro_f1 | 0.0432 | [0.0193, 0.0681] | yes | 234 | 125 | 9.3e-09 |
| all | fire_only_recall | 0.1736 | [0.0845, 0.2715] | yes | 234 | 125 | 9.3e-09 |
| all | smoke_only_recall | 0.0742 | [0.0510, 0.0984] | yes | 234 | 125 | 9.3e-09 |
| all | fire_and_smoke_recall | 0.0258 | [-0.0065, 0.0594] | no | 234 | 125 | 9.3e-09 |
| leak_free | accuracy | 0.0126 | [-0.0009, 0.0266] | no | 129 | 102 | 0.0869 |
| leak_free | macro_f1 | 0.0191 | [-0.0136, 0.0528] | no | 129 | 102 | 0.0869 |
| leak_free | fire_only_recall | 0.1310 | [0.0115, 0.2588] | yes | 129 | 102 | 0.0869 |
| leak_free | smoke_only_recall | 0.0232 | [-0.0029, 0.0491] | no | 129 | 102 | 0.0869 |
| leak_free | fire_and_smoke_recall | 0.0306 | [-0.0059, 0.0668] | no | 129 | 102 | 0.0869 |

### yolo26n_dfire_tuned (A) vs full_e1_native_r8 (B), 3130 images

| Subset | Metric | A - B | 95% CI | CI excludes 0 | A correct only | B correct only | McNemar p |
|---|---|---|---|---|---|---|---|
| all | accuracy | 0.0348 | [0.0230, 0.0473] | yes | 235 | 126 | 1.02e-08 |
| all | macro_f1 | 0.0431 | [0.0200, 0.0689] | yes | 235 | 126 | 1.02e-08 |
| all | fire_only_recall | 0.1736 | [0.0878, 0.2716] | yes | 235 | 126 | 1.02e-08 |
| all | smoke_only_recall | 0.0710 | [0.0472, 0.0953] | yes | 235 | 126 | 1.02e-08 |
| all | fire_and_smoke_recall | 0.0275 | [-0.0054, 0.0616] | no | 235 | 126 | 1.02e-08 |
| leak_free | accuracy | 0.0117 | [-0.0023, 0.0257] | no | 128 | 103 | 0.114 |
| leak_free | macro_f1 | 0.0152 | [-0.0176, 0.0467] | no | 128 | 103 | 0.114 |
| leak_free | fire_only_recall | 0.1190 | [0.0000, 0.2400] | no | 128 | 103 | 0.114 |
| leak_free | smoke_only_recall | 0.0217 | [-0.0040, 0.0465] | no | 128 | 103 | 0.114 |
| leak_free | fire_and_smoke_recall | 0.0306 | [-0.0058, 0.0651] | no | 128 | 103 | 0.114 |

### yolo26n_dfire (A) vs full_e1_native_r8_b8 (B), 3130 images

| Subset | Metric | A - B | 95% CI | CI excludes 0 | A correct only | B correct only | McNemar p |
|---|---|---|---|---|---|---|---|
| all | accuracy | 0.0319 | [0.0204, 0.0444] | yes | 234 | 134 | 2.09e-07 |
| all | macro_f1 | 0.0398 | [0.0153, 0.0655] | yes | 234 | 134 | 2.09e-07 |
| all | fire_only_recall | 0.2292 | [0.1343, 0.3264] | yes | 234 | 134 | 2.09e-07 |
| all | smoke_only_recall | 0.0604 | [0.0357, 0.0869] | yes | 234 | 134 | 2.09e-07 |
| all | fire_and_smoke_recall | -0.0223 | [-0.0572, 0.0134] | no | 234 | 134 | 2.09e-07 |
| leak_free | accuracy | 0.0093 | [-0.0047, 0.0238] | no | 131 | 111 | 0.222 |
| leak_free | macro_f1 | 0.0226 | [-0.0098, 0.0551] | no | 131 | 111 | 0.222 |
| leak_free | fire_only_recall | 0.2262 | [0.1000, 0.3457] | yes | 131 | 111 | 0.222 |
| leak_free | smoke_only_recall | 0.0116 | [-0.0168, 0.0368] | no | 131 | 111 | 0.222 |
| leak_free | fire_and_smoke_recall | -0.0172 | [-0.0546, 0.0208] | no | 131 | 111 | 0.222 |

### yolo26n_dfire (A) vs full_e1_native_r8 (B), 3130 images

| Subset | Metric | A - B | 95% CI | CI excludes 0 | A correct only | B correct only | McNemar p |
|---|---|---|---|---|---|---|---|
| all | accuracy | 0.0319 | [0.0201, 0.0447] | yes | 236 | 136 | 2.43e-07 |
| all | macro_f1 | 0.0398 | [0.0158, 0.0649] | yes | 236 | 136 | 2.43e-07 |
| all | fire_only_recall | 0.2292 | [0.1397, 0.3291] | yes | 236 | 136 | 2.43e-07 |
| all | smoke_only_recall | 0.0573 | [0.0325, 0.0844] | yes | 236 | 136 | 2.43e-07 |
| all | fire_and_smoke_recall | -0.0206 | [-0.0582, 0.0135] | no | 236 | 136 | 2.43e-07 |
| leak_free | accuracy | 0.0084 | [-0.0056, 0.0234] | no | 132 | 114 | 0.278 |
| leak_free | macro_f1 | 0.0187 | [-0.0119, 0.0510] | no | 132 | 114 | 0.278 |
| leak_free | fire_only_recall | 0.2143 | [0.0941, 0.3333] | yes | 132 | 114 | 0.278 |
| leak_free | smoke_only_recall | 0.0101 | [-0.0172, 0.0368] | no | 132 | 114 | 0.278 |
| leak_free | fire_and_smoke_recall | -0.0172 | [-0.0540, 0.0214] | no | 132 | 114 | 0.278 |

## Leak inflation analysis

**full_e1_native_r8_b8 (event-aware split) vs full_e1_foldersplit_b8 (folder split)**, 3130 test images, 2402 seen by the folder-split model

| Group | N | Event-split accuracy | Folder-split accuracy | Accuracy difference (95% CI) | McNemar p |
|---|---|---|---|---|---|
| seen_by_leaky_model | 2402 | 0.882 | 0.896 | -0.0137 [-0.0216, -0.0062] | 0.00061 |
| unseen_by_both | 728 | 0.923 | 0.929 | -0.0055 [-0.0179, 0.0082] | 0.523 |

## Figures

- `outputs/figures/confusion_base_all.png`
- `outputs/figures/confusion_base_leak_free.png`
- `outputs/figures/confusion_full_e1_foldersplit_b8_all.png`
- `outputs/figures/confusion_full_e1_foldersplit_b8_leak_free.png`
- `outputs/figures/confusion_full_e1_native_r8_b8_all.png`
- `outputs/figures/confusion_full_e1_native_r8_b8_leak_free.png`
- `outputs/figures/confusion_full_e1_native_r8_seed2_b8_all.png`
- `outputs/figures/confusion_full_e1_native_r8_seed2_b8_leak_free.png`
- `outputs/figures/confusion_full_e1_native_r8_all.png`
- `outputs/figures/confusion_full_e1_native_r8_leak_free.png`
- `outputs/figures/confusion_full_e1_r512_b8_all.png`
- `outputs/figures/confusion_full_e1_r512_b8_leak_free.png`
- `outputs/figures/confusion_full_e1_visionlora_b8_all.png`
- `outputs/figures/confusion_full_e1_visionlora_b8_leak_free.png`
- `outputs/figures/confusion_full_e1_visionlora_seed2_b8_all.png`
- `outputs/figures/confusion_full_e1_visionlora_seed2_b8_leak_free.png`
- `outputs/figures/confusion_full_e1_visionlora_seed3_b8_all.png`
- `outputs/figures/confusion_full_e1_visionlora_seed3_b8_leak_free.png`
- `outputs/figures/confusion_full_e1_visionlora_all.png`
- `outputs/figures/confusion_full_e1_visionlora_leak_free.png`
- `outputs/figures/confusion_yolo26n_dfire_all.png`
- `outputs/figures/confusion_yolo26n_dfire_leak_free.png`
- `outputs/figures/confusion_yolo26n_dfire_tuned_all.png`
- `outputs/figures/confusion_yolo26n_dfire_tuned_leak_free.png`
- `outputs/figures/per_class_f1.png`
- `outputs/figures/training_loss.png`
- `outputs/figures/training_curves.png`
- `outputs/figures/effects.png`
