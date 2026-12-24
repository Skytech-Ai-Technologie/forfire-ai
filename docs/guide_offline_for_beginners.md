# ForFire: how to proceed without internet (beginner's guide)

This guide is for someone who has never used a command prompt. It explains
what runs on your PC, what to do if something stops, and how to check that
work is progressing. Nothing in this project needs internet once the model
and dataset are on the disk, as they already are.

---

## 1. What you have

| What | Where it is | What it is for |
|---|---|---|
| Project folder | the repository root | All code and results |
| Dataset (D-Fire images) | `dfire/` | 21,527 fire/smoke images |
| The AI model | `the Hugging Face cache` | About 2.4 GB, already downloaded |
| Results | `outputs/` | Reports, metrics, trained model |
| Resume button | `resume.cmd` | Double-click to continue unfinished work |

**Do not delete or move** the project folder or the model folder.

---

## 2. The three rules

1. **Leave the PC switched on and awake** while work is running. If Windows
   sleeps, the work pauses (nothing is lost, but time is).
2. **If anything stops, double-click the same numbered file again.** It never
   repeats finished work. Every file is safe to run again at any time.
3. **Do not open two at once.** If a black window is already running work,
   leave it alone. The files refuse to start a second one.

---

## 3. Stop Windows from sleeping (do this once)

Work can take hours, and a sleeping PC stops it.

1. Press the Windows key, type **power & sleep settings**, press Enter.
2. Under **Screen and sleep**, set **"When plugged in, put my device to sleep after"** to **Never**.
3. Keep the laptop plugged into its charger.
4. You can let the screen turn off; that does not stop the work.

When all work is finished, set sleep back to its old value.

---

## 4. Step by step: start or continue the work

The files are in the repository root. Run them **one at a time, in this
order**, and wait for `All steps finished.` before starting the next.

| Order | File to double-click | What it does | Needs the graphics card | Rough time |
|---|---|---|---|---|
| 1 | `01_MAIN_experiments.cmd` | Test the trained model and the original model, compare them | Yes | about 8 hours |
| 2 | `02_EXTRA_experiments.cmd` | The extra experiments for the paper | Yes | about 16 hours |
| 3 | `04_YOLO_baseline.cmd` | The detector baseline (completed 16 Dec 2026) | Yes | a few hours |
| anytime | `05_CHECK_status.cmd` | Show what is done and what is left | No | seconds |
| after work | `06_BUILD_report.cmd` | Build the tables, figures and report | No | 1 minute |
| after work | `10_BACKUP_results.cmd` | Copy results to `D:\ForFire_backup_<date>` | No | 1 minute |
| optional | `07_RUN_tests.cmd` | Check the project code | No | seconds |
| optional | `08_TEST_one_image.cmd` | Analyse one image (drag it onto the icon) | Yes | 1 minute |
| optional | `09_OPEN_dashboard.cmd` | Open the results dashboard in the browser | No | while open |
| only if stuck | `11_STOP_all_work.cmd` | Stop everything | No | seconds |

`03_EVERYTHING_in_order.cmd` runs 1, 2 and 3 one after the other (about 25
hours). `resume.cmd` is the same as file 01.

### The v2 files (reviewer fixes)

The files whose names start with `v2_` are the follow-up experiments that
answer the weaknesses a reviewer would attack. They work exactly like the files
above: offline, one at a time, double-click again to resume.

- `v2_01_RUN_ALL_fixes.cmd` runs every fix in order and then rebuilds the
  report and the paper (about 10 GPU-hours). You can start it and walk away.
- `v2_02_STATUS.cmd` shows what is done and what is left.
- The individual files are `v2_10` (format compliance, no graphics card),
  `v2_20` (two extra seeds), `v2_30` (one-image-at-a-time test), `v2_40`
  (repeat timing), `v2_50` (detector threshold tuning), `v2_60` (annotation
  audit sheets) and `v2_61` (your own external images).
- `v2_61` needs images and labels first; the README section "Reviewer-fix
  experiments (v2)" explains the folder and CSV format.
- `v2_90_REBUILD_report_and_paper.cmd` rebuilds the report and the paper
  without running any experiment.

To start:

1. Open **File Explorer** and go to the repository root.
2. Double-click the file you want.
3. A black window opens. Lines of text appear. This is normal.
4. Leave the window open. You can minimize it, but do not close it.
5. When finished the window says `All steps finished.` and waits for a key.

If you close the window by mistake, or the PC restarts: double-click the same
file again. It continues from where it stopped.

---

## 5. How to read the window

| Text you see | What it means |
|---|---|
| `[skip] ... already finished` | That step is done and was skipped |
| `[run] ...` | That step is working now |
| `49 predictions already saved; 3081 to go` | It resumed from where it stopped |
| `475/3130 0.241 img/s ... remaining ~184 min` | Progress: 475 of 3130 images, about 3 hours left |
| `[done] ...` | That step finished successfully |
| `All steps finished.` | Everything is complete |
| `[fail] ... exited with 1` | Something went wrong. Go to section 7 |

The "remaining" time goes up and down. That is normal: some images take
longer than others.

---

## 6. How to check progress without starting anything

1. Hold **Shift** and right-click on empty space inside
   the repository root, then choose **"Open PowerShell window here"**
   (or "Open in Terminal").
2. Type this and press Enter:

   ```
   python scripts\resume_pipeline.py --status
   ```

3. Each line shows `[done]` or `[todo]` for every step.

To see how many images are finished, open
`outputs/predictions` and look at the number of lines in
the `.jsonl` file (right-click, Open with, Notepad; the total is 3,130 per
model). Two files appear over time: `full_e1_native_r8_test.jsonl` (the
trained model) and `base_test.jsonl` (the original model).

---

## 7. If something goes wrong

### The window closed or the PC restarted
Double-click `resume.cmd`. It continues from the last saved image.

### It says `[fail] ... exited with 1`
1. Scroll up in the window and read the last few lines. They name the error.
2. Double-click `resume.cmd` once more. Some errors are caused by a temporary
   problem and do not repeat.
3. If it fails again at the same place, **do not delete anything**. Take a
   screenshot or copy the last lines into a text file, and report it when you
   are back online.

### It says "Another runner is already executing"
Work is already running in another window. Close this new window and let the
other one continue.

### A message about "out of memory" or "CUDA"
Another program is using the graphics card. Close games, video editing or
other AI tools, then double-click `resume.cmd`.

### The PC is very slow or hot
That is expected while it works. Do not run games or other heavy programs at
the same time. Make sure the laptop's vents are not blocked.

---

## 8. What does need internet (none of it is needed now)

| Task | Internet? |
|---|---|
| Training and evaluating the model | No |
| Resuming work with `resume.cmd` | No |
| Reading results in `outputs` | No |
| Installing or updating Python packages | Yes |
| Downloading another model | Yes |
| Talking to the AI assistant | Yes |

If you lose internet, the work continues by itself. You only lose the ability
to chat until the connection is back. All results are saved on the disk.

---

## 9. What is being computed, in plain words

| Step | Plain meaning |
|---|---|
| 1. `eval_full_e1_native_r8` | Test the trained model on 3,130 images it has never seen |
| 2. `eval_base` | Test the original, untrained model on the same 3,130 images |
| 3. `compare_ft_vs_base` | Compare the two, image by image, with statistics |

Expected total time: about 6 hours of PC time for steps 1 and 2 together.
Step 3 takes under a minute.

---

## 10. Where the results appear when finished

| File | Contains |
|---|---|
| `outputs\metrics\full_e1_native_r8_test.json` | Scores of the trained model |
| `outputs\metrics\base_test.json` | Scores of the original model |
| `outputs\reports\comparison_full_e1_native_r8_vs_base_test.json` | The statistical comparison |
| `outputs\tables\*.csv` | The same numbers as tables you can open in Excel |
| `outputs\adapters\full_e1_native_r8` | The trained model (34 MB) |

**Back up the `outputs` folder** by copying it to a USB stick or another
drive once the work is finished.

---

## 11. Quick checklist

- [ ] Laptop plugged into the charger
- [ ] Sleep set to **Never** (section 3)
- [ ] `resume.cmd` double-clicked; black window left open
- [ ] No games or heavy programs running
- [ ] When the window says `All steps finished.`, copy `outputs` to a backup
- [ ] Set sleep back to its old value
