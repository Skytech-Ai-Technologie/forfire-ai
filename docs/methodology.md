# Methodology (facts and decisions, as implemented)

This file records what was done and why. It contains no performance claims;
all numbers are in `outputs/report/summary.md`, generated from saved metrics.

## 1. Data

- **Source:** a local copy of D-Fire, 21,527 JPG images with YOLO labels.
  `dataset.yaml` declares `0 = smoke`, `1 = fire`. The mapping is read from
  that file and cross-checked against the configuration at every run.
- **Two partitions exist in this copy.** The folder layout
  (`images/train|val|test`) and the list files (`train.txt`, `val.txt`,
  `test.txt`, identical to `split_manifest.csv`) assign the same images to
  different splits.
  - List files: all 673 events (video sources) lie inside a single split.
  - Folder layout: 537 of 673 events are spread over several splits.
  - **Decision:** the list files are used for every main experiment.
- **Exclusions.** 294 images contain malformed annotations (333 boxes that
  overshoot the image by up to 0.094 of its size, 18 boxes with zero size).
  They are excluded from all splits and listed in the manifest.
- **Clipping.** 46 boxes overshoot the image edge by at most 0.001 (about one
  pixel). They are clipped to the edge; the count is stored with the data.
- **Negatives.** An existing empty label file is a negative image. Its answer
  is `"objects": []` and `"scene_label": "neither"`. Nothing else is said
  about the image.
- **Near-duplicates.** No two files are byte-identical. With a 64-bit
  perceptual hash (dHash), 644 of 3,264 usable test images have a
  training or validation image at Hamming distance 0, and 1,024 at distance
  at most 1. The cause seen in the images is fixed cameras whose empty
  scene recurs across events.
  - **Decision:** images are not moved. Evaluations are reported on the full
    test set and on the leak-free subset (test images with no train/validation
    image within distance 1: 2,241 of the 3,130 evaluated records).

## 2. Task and answer format

One image, one fixed instruction. The answer is JSON with `fire_detected`,
`smoke_detected`, `objects` (class and normalised centre-format box
`[x_center, y_center, width, height]`), and `scene_label`. The content comes
only from the annotation: class labels and boxes. No other property of the
scene is described, because none is annotated.

## 3. Training setup (measured)

- Model `Qwen3-VL-2B-Instruct` in a pre-quantised 4-bit build, LoRA rank 8 on
  the language and attention/MLP modules, vision tower frozen (8.72 million
  trainable parameters).
- Images at native resolution through the model's own processor. The
  framework's default would shrink every image to a 512-pixel budget
  (about 144 image tokens for a 720p frame instead of about 880); this is a
  configuration setting and the 512-pixel variant is an ablation.
- Sequence limit 2,048 tokens; records longer than the limit are dropped
  rather than truncated (1.03% of training records). At native resolution the
  median training example is 1,020 tokens.
- Batch size 1 with 8 gradient-accumulation steps, 8-bit AdamW, learning rate
  2e-4 with linear decay, one epoch, loss on the assistant answer only.
- First batch of every run is inspected: the image tensors are present, the
  number of image tokens matches the processor's grid, and the supervised
  text begins with the JSON answer.

## 4. Evaluation protocols

- **Test set:** the event-aware test split. Records whose prompt exceeds
  2,048 tokens are excluded (98 of 3,228), by the same rule for every model.
- **Headline protocol:** greedy decoding, one image per call. Used for the
  base-versus-fine-tuned comparison.
- **Batched protocol (ablations only):** 8 images per call, applied
  identically to every model compared. Batched arithmetic can flip near-tied
  greedy choices; the size of that effect is measured by
  `scripts/check_decoding_stability.py` and reported with the ablations.
- **Scoring rules.**
  - An output that does not parse as JSON, or violates the schema, is a
    wrong scene prediction and counts as a miss for its true class.
  - For the fire and smoke flags, an unparseable output counts as "not
    detected": a missed detection where the flag is true, and no alarm where
    it is false.
  - Boxes are matched one-to-one by class and IoU (highest IoU first).
    Precision and recall are reported at IoU 0.3, 0.5 and 0.75. No AP or mAP
    is reported for the VLM because its boxes carry no confidence score.
  - Scene accuracy and macro-F1 of the VLM are never compared with a
    detector's mAP.
- **Latency:** measured only on images generated one at a time, including
  image read, preprocessing and full generation, after warm-up. A timing that
  spans an interruption of the PC (> 600 s) is discarded and counted.

## 5. Statistics

- 95% confidence intervals by bootstrapping over test images (1,000
  resamples, fixed seed).
- Model comparisons are paired per image: bootstrap interval of the
  difference, and an exact McNemar test on which model was right more often.
  A difference is described as an effect only when its interval excludes zero.
- A single training run per configuration is reported as such. The repeat-seed
  run quantifies training variability.

## 6. Known limitations of this study

- One dataset, collected from a few camera types in one region.
- Fixed-camera near-duplicates between splits remain even with the event-aware
  split; the leak-free subset is an approximation based on a 64-bit hash.
- No hard-negative set (fog, steam, dust) and no external test set exist yet.
- Greedy decoding of box coordinates is not stable to the last digits.
- Training variability is measured with one repeat seed at most.
- The dataset and model licences must be confirmed from their sources before
  publication.
