# ForFire v2: reviewer-fix experiments

Generated automatically from the saved v2 result files. Every number is copied from a file; nothing is typed by hand.

## Fix A. Format compliance vs scene understanding (valid-only comparison)

| Model | Schema-valid | Schema-valid rate | Accuracy (all images) | Accuracy among valid | Macro-F1 among valid |
|---|---|---|---|---|---|
| base | 1687/3130 | 53.9% | 0.438 | 0.813 | 0.456 |
| full_e1_foldersplit_b8 | 3085/3130 | 98.6% | 0.904 | 0.917 | 0.843 |
| full_e1_native_r8_b8 | 3060/3130 | 97.8% | 0.892 | 0.912 | 0.839 |
| full_e1_native_r8_seed2_b8 | 3086/3130 | 98.6% | 0.898 | 0.911 | 0.835 |
| full_e1_native_r8 | 3063/3130 | 97.9% | 0.892 | 0.911 | 0.839 |
| full_e1_r512_b8 | 3042/3130 | 97.2% | 0.868 | 0.893 | 0.789 |
| full_e1_visionlora_b8 | 3090/3130 | 98.7% | 0.933 | 0.945 | 0.892 |
| full_e1_visionlora_seed2_b8 | 3084/3130 | 98.5% | 0.933 | 0.946 | 0.897 |
| full_e1_visionlora_seed3_b8 | 3056/3130 | 97.6% | 0.914 | 0.936 | 0.874 |
| full_e1_visionlora | 3091/3130 | 98.8% | 0.933 | 0.944 | 0.889 |
| yolo26n_dfire | 3130/3130 | 100.0% | 0.924 | 0.924 | 0.864 |
| yolo26n_dfire_tuned | 3130/3130 | 100.0% | 0.927 | 0.927 | 0.867 |

Paired comparison restricted to images where BOTH models produced a schema-valid output:

| Model | n (both valid) | Accuracy model | Accuracy base | Difference | McNemar p |
|---|---|---|---|---|---|
| full_e1_foldersplit_b8 | 1673 | 0.929 | 0.814 | +0.116 [+0.099, +0.133] | 3.24e-43 |
| full_e1_native_r8_b8 | 1668 | 0.927 | 0.817 | +0.111 [+0.094, +0.128] | 5.07e-38 |
| full_e1_native_r8_seed2_b8 | 1676 | 0.924 | 0.814 | +0.110 [+0.094, +0.127] | 1.87e-38 |
| full_e1_native_r8 | 1670 | 0.927 | 0.816 | +0.111 [+0.095, +0.129] | 2.82e-38 |
| full_e1_r512_b8 | 1669 | 0.907 | 0.816 | +0.090 [+0.074, +0.108] | 3.92e-28 |
| full_e1_visionlora_b8 | 1680 | 0.968 | 0.816 | +0.152 [+0.134, +0.171] | 1.19e-61 |
| full_e1_visionlora_seed2_b8 | 1678 | 0.968 | 0.816 | +0.152 [+0.133, +0.171] | 4.46e-63 |
| full_e1_visionlora_seed3_b8 | 1673 | 0.955 | 0.816 | +0.139 [+0.120, +0.157] | 3.58e-50 |
| full_e1_visionlora | 1681 | 0.967 | 0.816 | +0.152 [+0.133, +0.170] | 1.19e-61 |
| yolo26n_dfire | 1687 | 0.955 | 0.813 | +0.142 [+0.122, +0.161] | 4.38e-50 |
| yolo26n_dfire_tuned | 1687 | 0.950 | 0.813 | +0.137 [+0.117, +0.158] | 5.48e-42 |

## Fix B. Repeat seeds of the vision+language model

| Seed | Accuracy | Macro-F1 | Fire-only recall | Schema-valid | Leak-free accuracy |
|---|---|---|---|---|---|
| 3407 | 0.933 | 0.882 | 0.632 | 98.7% | 0.925 |
| 1234 | 0.933 | 0.885 | 0.618 | 98.5% | 0.921 |
| 2025 | 0.914 | 0.857 | 0.535 | 97.6% | 0.904 |

- Seeds present: 3; accuracy mean 0.9266 (sd 0.0109), range 0.9141-0.9332; macro-F1 mean 0.8746 (sd 0.0153).
- full_e1_visionlora_seed2_b8 vs full_e1_visionlora_b8 (all, n=3130): accuracy -0.0006 [-0.0077, +0.0067], McNemar p = 0.931.
- full_e1_visionlora_seed2_b8 vs full_e1_visionlora_b8 (leak_free, n=2141): accuracy -0.0037 [-0.0121, +0.0051], McNemar p = 0.475.
- full_e1_visionlora_seed3_b8 vs full_e1_visionlora_b8 (all, n=3130): accuracy -0.0192 [-0.0272, -0.0109], McNemar p = 3.7e-06.
- full_e1_visionlora_seed3_b8 vs full_e1_visionlora_b8 (leak_free, n=2141): accuracy -0.0206 [-0.0304, -0.0103], McNemar p = 3.91e-05.

## Fix C. Protocol-matched evaluation of the headline model (one image at a time)

| Evaluation | n | Accuracy | 95% CI | Macro-F1 | Median latency (s) |
|---|---|---|---|---|---|
| Base (single, existing) | 3130 | 0.438 | [0.421, 0.456] | 0.291 | 5.9 |
| Vision+language, single-image | 3130 | 0.933 | [0.924, 0.941] | 0.879 | 5.4 |
| Vision+language, batched-8 (existing) | 3130 | 0.933 | [0.924, 0.941] | 0.882 | n/a |

- Vision+language single vs base (both single-image): accuracy +0.494 [+0.476, +0.512] (n=3130), McNemar p = 0; leak-free +0.539 [+0.517, +0.560].
- Single-image vs batched-8 protocol, same model: accuracy -0.001 [-0.003, +0.002] (n=3130), McNemar p = 0.804; leak-free -0.001 [-0.005, +0.002].

## Fix D. Training-time audit (repeat timing of the language-only run)

| Run | Vision LoRA | Seed | Steps | Minutes | s/step | Total FLOPs | Epoch train_loss | Peak GB |
|---|---|---|---|---|---|---|---|---|
| pilot_native_01 | no | 3407 | 20 | 2.0 | 5.95 | 1.42e+15 | 0.606 | 4.96 |
| full_e1_native_r8 | no | 3407 | 1837 | 106.9 | 3.49 | 1.30e+17 | 0.354 | 4.80 |
| full_e1_native_r8_seed2 | no | 1234 | 1837 | 109.7 | 3.58 | 1.30e+17 | 0.353 | 5.08 |
| full_e1_r512 | no | 3407 | 1837 | 77.2 | 2.52 | 5.86e+16 | 0.368 | 4.67 |
| full_e1_foldersplit | no | 3407 | 1714 | 93.1 | 3.26 | 1.20e+17 | 0.359 | 4.78 |
| full_e1_visionlora | yes | 3407 | 1837 | 19.6 | 0.64 | 1.30e+17 | 0.039 | 5.08 |
| full_e1_visionlora_seed2 | yes | 1234 | 1837 | 164.5 | 5.37 | 1.30e+17 | 0.342 | 5.02 |
| full_e1_visionlora_seed3 | yes | 2025 | 1837 | 162.8 | 5.32 | 1.30e+17 | 0.341 | 5.09 |
| full_e1_native_r8_retime | no | 3407 | 1837 | 87.4 | 2.86 | 1.30e+17 | 0.353 | 4.71 |

- vision_over_native_seconds: 0.183
- retime_over_native_seconds: 0.818
- vision_over_retime_seconds: 0.224
- full_e1_visionlora_seed2_over_vision_seconds: 8.401
- full_e1_visionlora_seed3_over_vision_seconds: 8.311

## Fix E. YOLO confidence threshold tuned on validation

- Validation records: 3083; threshold chosen on validation: **0.15** (old fixed value 0.25).
- Test accuracy at chosen threshold: 0.927 (95% CI [0.917, 0.936]), macro-F1 0.867; at old threshold: 0.924.

| Threshold | Validation accuracy | Validation macro-F1 |
|---|---|---|
| 0.05 | 0.901 | 0.797 |
| 0.10 | 0.908 | 0.821 |
| 0.15 | 0.914 | 0.843 |
| 0.20 | 0.912 | 0.848 |
| 0.25 | 0.906 | 0.840 |
| 0.30 | 0.897 | 0.829 |
| 0.35 | 0.886 | 0.822 |
| 0.40 | 0.867 | 0.800 |
| 0.45 | 0.847 | 0.776 |
| 0.50 | 0.814 | 0.738 |
| 0.55 | 0.781 | 0.697 |
| 0.60 | 0.744 | 0.650 |
| 0.70 | 0.657 | 0.522 |
| 0.80 | 0.557 | 0.346 |
| 0.90 | 0.473 | 0.173 |

- Vision+language batched vs tuned detector: accuracy +0.007 [-0.004, +0.016] (n=3130), McNemar p = 0.207; leak-free +0.016 [+0.003, +0.029].
- Vision+language single vs tuned detector: accuracy +0.006 [-0.004, +0.016] (n=3130), McNemar p = 0.254; leak-free +0.014 [+0.001, +0.028].
- Tuned detector vs language-only LoRA: accuracy +0.035 [+0.023, +0.047] (n=3130), McNemar p = 9.3e-09; leak-free +0.013 [-0.001, +0.027].

## Fix F. Annotation audit sheet and external / hard-negative evaluation

- Audit sheet built from `outputs\predictions\full_e1_visionlora_b8_test.jsonl`: 60 random test images + 40 schema-valid model errors (error pool 169); 100 rows in `outputs\audit\audit_template.csv` with sheets sheet_01.png, sheet_02.png, sheet_03.png, sheet_04.png, sheet_05.png.
- Human step still open: fill `audit_verdict` and `audit_notes` in that CSV.
- External set `external` (n=100): accuracy 0.990, macro-F1 0.497, schema-valid 99.0%; fire recall 0.000 FPR 0.000; smoke recall 0.980 FPR 0.000.

