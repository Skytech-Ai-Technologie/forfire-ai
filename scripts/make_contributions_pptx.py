"""Build the research-contributions presentation for the ForFire project.

    python scripts/make_contributions_pptx.py

Reads the evidence figures from paper/figures and writes
presentation/ForFire_Research_Contributions.pptx. Every number in the deck
comes from the project's saved result files under outputs/ (metrics, reports,
training_time_audit, visionlora_seed_variance, valid_only_comparison,
decoding_stability, leak inflation, latency probe).
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "presentation" / "assets"
OUT = ROOT / "presentation" / "ForFire_Research_Contributions.pptx"

# ------------------------------------------------------------------ palette
PRIMARY = RGBColor(0x1E, 0x4F, 0xA8)
DEEP = RGBColor(0x0E, 0x3F, 0x8C)
MID = RGBColor(0x3D, 0x7B, 0xD9)
LIGHT = RGBColor(0xE8, 0xEF, 0xF8)
LIGHT2 = RGBColor(0xF0, 0xF5, 0xFC)
BG = RGBColor(0xFF, 0xFF, 0xFF)
TEXT = RGBColor(0x1A, 0x22, 0x30)
MUTED = RGBColor(0x4A, 0x55, 0x68)
FAINT = RGBColor(0x8B, 0x97, 0xA8)
LINE = RGBColor(0xD6, 0xDC, 0xE5)
LINE2 = RGBColor(0xE5, 0xE7, 0xEB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE = RGBColor(0xC9, 0xD8, 0xF0)
WARN = RGBColor(0xD9, 0x53, 0x4F)
AMBER = RGBColor(0xA6, 0x6A, 0x00)

SANS = "Segoe UI"
SERIF = "Georgia"
MONO = "Consolas"

TOTAL_PAGES = 21
WARNINGS: list[str] = []


def px(v: float) -> Emu:
    return Emu(int(round(v * 9525)))


def P(px_size: float) -> Pt:
    return Pt(px_size * 0.75)


# ------------------------------------------------------------------ helpers
def add_text(slide, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, name=""):
    """paras: list of dicts {text | runs, size(px), color, bold, align, line, before, after, font}."""
    tb = slide.shapes.add_textbox(px(x), px(y), px(w), px(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    need = 0.0
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        size = para.get("size", 20)
        line = para.get("line", 1.24)
        p.line_spacing = line
        p.space_before = P(para.get("before", 0))
        p.space_after = P(para.get("after", 0))
        p.alignment = para.get("align", PP_ALIGN.LEFT)
        runs = para.get("runs")
        if runs is None:
            runs = [(para.get("text", ""), {})]
        plain = ""
        for text, style in runs:
            r = p.add_run()
            r.text = text
            plain += text
            r.font.size = P(style.get("size", size))
            r.font.bold = style.get("bold", para.get("bold", False))
            r.font.italic = style.get("italic", False)
            r.font.color.rgb = style.get("color", para.get("color", TEXT))
            r.font.name = style.get("font", para.get("font", SANS))
        per_line = max(1.0, w / (0.53 * size))
        lines = max(1, math.ceil(len(plain) / per_line))
        need += lines * size * line * 1.18 + para.get("before", 0) + para.get("after", 0)
    if need > h * 1.04:
        WARNINGS.append(f"TEXT {name or paras[0].get('text', '')[:30]!r}: need ~{need:.0f}px > box {h}px (w={w})")
    return tb


def add_rect(slide, x, y, w, h, fill=None, line=None, line_w=1.0, shape=MSO_SHAPE.RECTANGLE, radius=None):
    s = slide.shapes.add_shape(shape, px(x), px(y), px(w), px(h))
    s.shadow.inherit = False
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(line_w)
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        try:
            s.adjustments[0] = radius
        except Exception:
            pass
    s.text_frame.word_wrap = True
    return s


def add_card(slide, x, y, w, h, fill=WHITE, line=LINE):
    return add_rect(slide, x, y, w, h, fill=fill, line=line, line_w=0.75)


def add_kpi(slide, x, y, w, value, label, sub=None, value_size=52, value_color=PRIMARY, label_size=15):
    add_text(slide, x, y, w, value_size * 1.18,
             [{"text": value, "size": value_size, "bold": True, "color": value_color, "line": 1.0}], name=f"kpi {value}")
    yy = y + value_size * 1.2
    add_text(slide, x, yy, w, label_size * 1.5,
             [{"text": label, "size": label_size, "color": TEXT, "bold": True, "line": 1.15}], name=f"kpi-label {label}")
    if sub:
        add_text(slide, x, yy + label_size * 1.45, w, 40,
                 [{"text": sub, "size": 13.5, "color": MUTED, "line": 1.25}], name=f"kpi-sub {sub}")


def set_cell_border(cell, color=LINE2, width_px=1.0):
    tcPr = cell._tc.get_or_add_tcPr()
    ln = tcPr.find(qn("a:lnB"))
    if ln is not None:
        tcPr.remove(ln)
    lnB = tcPr.makeelement(qn("a:lnB"), {"w": str(int(width_px * 9525)), "cap": "flat", "cmpd": "sng", "algn": "ctr"})
    fill = lnB.makeelement(qn("a:solidFill"), {})
    clr = fill.makeelement(qn("a:srgbClr"), {"val": str(color)})
    fill.append(clr)
    lnB.append(fill)
    tcPr.insert(0, lnB)


def add_table(slide, x, y, col_widths, rows, row_h=40, header_h=42, font=17, header_font=16.5,
              aligns=None, highlight_rows=(), bold_rows=(), row_heights=None, header_fill=PRIMARY,
              name="table", first_col_bold=False):
    n_rows, n_cols = len(rows), len(rows[0])
    heights = [header_h] + (list(row_heights) if row_heights else [row_h] * (n_rows - 1))
    total_w = sum(col_widths)
    total_h = sum(heights)
    shape = slide.shapes.add_table(n_rows, n_cols, px(x), px(y), px(total_w), px(total_h))
    table = shape.table
    table.first_row = False
    table.horz_banding = False
    for i, w in enumerate(col_widths):
        table.columns[i].width = px(w)
    for j, h in enumerate(heights):
        table.rows[j].height = px(h)
    aligns = aligns or ([PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * (n_cols - 1))
    for j, row in enumerate(rows):
        for i, raw in enumerate(row):
            cell = table.cell(j, i)
            cell.margin_left = cell.margin_right = px(7)
            cell.margin_top = cell.margin_bottom = px(3)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if j == 0:
                cell.fill.fore_color.rgb = header_fill
            elif j in highlight_rows:
                cell.fill.fore_color.rgb = LIGHT
            else:
                cell.fill.fore_color.rgb = WHITE if j % 2 == 1 else LIGHT2
            set_cell_border(cell, LINE if j == 0 else LINE2, 1.0)
            spec = raw if isinstance(raw, dict) else {"text": str(raw)}
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = aligns[i]
            p.line_spacing = 1.12
            r = p.add_run()
            r.text = spec["text"]
            r.font.name = SANS
            r.font.size = P(spec.get("size", header_font if j == 0 else font))
            r.font.bold = spec.get("bold", True if j == 0 else (j in bold_rows or (first_col_bold and i == 0)))
            r.font.color.rgb = spec.get("color", WHITE if j == 0 else TEXT)
            # fit estimate
            if j > 0:
                per_line = max(1.0, (col_widths[i] - 14) / (0.53 * font))
                lines = max(1, math.ceil(len(spec["text"]) / per_line))
                need = lines * font * 1.12 * 1.2 + 8
                if need > heights[j] * 1.02:
                    WARNINGS.append(f"TABLE {name} r{j}c{i}: need ~{need:.0f}px > row {heights[j]}px :: {spec['text'][:40]!r}")
    return table


def new_slide(prs, bg=BG):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = bg
    return slide


def content_slide(prs, kicker, title, page):
    slide = new_slide(prs)
    add_text(slide, 60, 40, 1000, 20,
             [{"text": kicker, "size": 13, "bold": True, "color": PRIMARY, "line": 1.0}], name="kicker")
    add_text(slide, 60, 62, 1160, 48,
             [{"text": title, "size": 32, "bold": True, "color": TEXT, "line": 1.08}], name=f"title p{page}")
    add_rect(slide, 60, 122, 1160, 1, fill=LINE)
    add_text(slide, 60, 678, 800, 18,
             [{"text": "ForFire Research Project  ·  Structured fire and smoke reporting  ·  D-Fire test set, n = 3,130",
               "size": 12, "color": FAINT, "line": 1.0}], name="footer")
    add_text(slide, 1060, 678, 160, 18,
             [{"text": f"{page:02d} / {TOTAL_PAGES}", "size": 12, "bold": True, "color": PRIMARY, "line": 1.0,
               "align": PP_ALIGN.RIGHT}], name="pagenum")
    return slide


def conclusion_bar(slide, y, text, h=46):
    add_rect(slide, 60, y, 1160, h, fill=DEEP)
    add_text(slide, 78, y, 1124, h,
             [{"text": text, "size": 16.5, "bold": True, "color": WHITE, "line": 1.15}],
             anchor=MSO_ANCHOR.MIDDLE, name="conclusion")


def section_slide(prs, number, title, bullets, page):
    slide = new_slide(prs, bg=DEEP)
    add_text(slide, 60, 100, 400, 240,
             [{"text": number, "size": 190, "bold": True, "color": MID, "line": 0.95}], name="section number")
    add_text(slide, 60, 360, 1100, 60,
             [{"text": title, "size": 42, "bold": True, "color": WHITE, "line": 1.1}], name="section title")
    add_rect(slide, 60, 438, 80, 3, fill=MID)
    paras = [{"text": b, "size": 18, "color": PALE, "line": 1.45, "after": 6} for b in bullets]
    add_text(slide, 60, 468, 1080, 160, paras, name="section bullets")
    add_text(slide, 1060, 678, 160, 18,
             [{"text": f"{page:02d} / {TOTAL_PAGES}", "size": 12, "bold": True, "color": PALE, "line": 1.0,
               "align": PP_ALIGN.RIGHT}], name="pagenum")
    return slide


# ------------------------------------------------------------------ slides
def slide_01_cover(prs):
    s = new_slide(prs)
    add_rect(s, 0, 0, 1280, 10, fill=PRIMARY)
    add_text(s, 60, 92, 900, 22,
             [{"text": "RESEARCH CONTRIBUTIONS  ·  DECEMBER 2026", "size": 13.5, "bold": True, "color": PRIMARY, "line": 1.0}])
    add_text(s, 60, 128, 860, 210, [
        {"text": "Structured Fire and Smoke Scene Interpretation from a 2B Vision-Language Model",
         "size": 46, "bold": True, "color": DEEP, "font": SERIF, "line": 1.12},
    ], name="cover title")
    add_text(s, 60, 352, 820, 80, [
        {"text": "What the project establishes: a parameter-efficient recipe, six evidence-backed contributions, "
                 "and the limits measured on D-Fire.", "size": 19, "color": MUTED, "line": 1.35},
    ], name="cover subtitle")
    add_rect(s, 60, 448, 800, 1, fill=LINE)
    add_text(s, 60, 468, 800, 24,
             [{"text": "ForFire Research Project   ·   D-Fire benchmark   ·   Qwen3-VL-2B-Instruct + LoRA r = 8   ·   December 2026",
               "size": 13.5, "color": MUTED, "line": 1.0}], name="cover info")

    # right stat panel
    add_card(s, 940, 126, 280, 372, fill=LIGHT, line=LINE)
    stats = [
        ("0.933", "scene accuracy", "vision+language LoRA, n = 3,130"),
        ("98.7%", "schema-valid outputs", "vs 53.9% for the unadapted model"),
        ("11.9M", "trainable parameters", "LoRA r = 8 on a 4-bit 2B model"),
    ]
    for i, (v, lab, sub) in enumerate(stats):
        yy = 150 + i * 118
        add_text(s, 966, yy, 230, 54, [{"text": v, "size": 44, "bold": True, "color": PRIMARY, "line": 1.0}])
        add_text(s, 966, yy + 54, 230, 22, [{"text": lab, "size": 15.5, "bold": True, "color": TEXT, "line": 1.1}])
        add_text(s, 966, yy + 78, 230, 22, [{"text": sub, "size": 12.5, "color": MUTED, "line": 1.15}])
        if i < 2:
            add_rect(s, 966, yy + 106, 228, 1, fill=LINE)

    add_text(s, 60, 620, 1160, 44, [
        {"text": "Model outputs are predictions that require human verification. Research prototype, not a certified life-safety system.",
         "size": 13, "color": FAINT, "line": 1.3},
    ], name="cover disclaimer")


def slide_02_contents(prs):
    s = content_slide(prs, "CONTENTS", "What this deck covers", 2)
    items = [
        ("01", "Problem, data and protocol",
         "What the task is, what the D-Fire audit found, and why every comparison is paired on the same images.", "Slides 3–5"),
        ("02", "Method and headline result",
         "QLoRA on Qwen3-VL-2B, the main test table, and the error profile of the best model.", "Slides 6–9"),
        ("03", "Six contributions in evidence",
         "C1–C6: each claim with its numbers, comparison tables and paired statistics.", "Slides 10–17"),
        ("04", "Limits, robustness and next steps",
         "The reviewer-fix programme: what has been run, what changed, and what remains open.", "Slides 18–21"),
    ]
    for i, (num, title, desc, rng) in enumerate(items):
        y = 152 + i * 108
        add_text(s, 60, y, 80, 54, [{"text": num, "size": 42, "bold": True, "color": PRIMARY, "line": 1.0}])
        add_text(s, 160, y - 2, 720, 32, [{"text": title, "size": 23, "bold": True, "color": TEXT, "line": 1.1}])
        add_text(s, 160, y + 32, 780, 50, [{"text": desc, "size": 14.5, "color": MUTED, "line": 1.22}])
        add_text(s, 960, y + 4, 260, 22, [{"text": rng, "size": 13.5, "bold": True, "color": FAINT,
                                            "align": PP_ALIGN.RIGHT, "line": 1.0}])
        if i < 3:
            add_rect(s, 60, y + 90, 1160, 1, fill=LINE2)
    conclusion_bar(s, 592, "Central claim: a 2B model with 11.9M trainable parameters reaches 0.933 scene accuracy and 98.7% "
                           "schema-valid structured reports — with fire-only scenes and box localisation still open.")


def slide_03_section(prs):
    section_slide(prs, "01", "Problem, data and evaluation protocol", [
        "A camera image must become a structured report: presence flags, boxes and a scene label",
        "D-Fire audit: two conflicting partitions, repeated events and near-duplicate frames",
        "Every model is compared on the same 3,130 records with paired statistics",
    ], 3)


def slide_04_task(prs):
    s = content_slide(prs, "01  ·  PROBLEM", "From one image to a structured, checkable report", 4)
    add_text(s, 60, 150, 560, 360, [
        {"text": "Camera networks produce far more frames than operators can review. A detector that alarms on fog, steam "
                 "or sunset is quickly ignored, so the useful output is not only a box but a description an operator or a "
                 "downstream system can check: is there fire, is there smoke, where, and what kind of scene is it?",
         "size": 16, "color": TEXT, "line": 1.38, "after": 14},
        {"text": "The project asks whether a small open vision-language model — Qwen3-VL-2B-Instruct, adapted with "
                 "low-rank fine-tuning on one consumer laptop GPU — can produce that report in a single pass, and how "
                 "it compares with a conventional detector trained on the same data.",
         "size": 16, "color": TEXT, "line": 1.38},
    ], name="task text")

    add_card(s, 650, 150, 570, 250, fill=LIGHT2, line=LINE)
    add_text(s, 670, 162, 530, 24, [{"text": "Output schema — one JSON object per image", "size": 15, "bold": True,
                                       "color": PRIMARY, "line": 1.0}])
    code = ("{\n"
            "  \"fire_detected\": true,\n"
            "  \"smoke_detected\": true,\n"
            "  \"objects\": [\n"
            "    {\"class\": \"fire\",  \"bbox_xywh_normalized\": [x, y, w, h]},\n"
            "    {\"class\": \"smoke\", \"bbox_xywh_normalized\": [x, y, w, h]}\n"
            "  ],\n"
            "  \"scene_label\": \"fire_and_smoke\"\n"
            "}")
    add_text(s, 670, 192, 530, 196, [{"text": code, "size": 13.5, "color": TEXT, "font": MONO, "line": 1.3}],
             name="schema code")

    classes = [("fire_only", "144"), ("smoke_only", "943"), ("fire_and_smoke", "582"), ("neither", "1,461")]
    for i, (name, sup) in enumerate(classes):
        x = 650 + i * 144
        add_card(s, x, 418, 134, 74, fill=WHITE, line=LINE)
        add_text(s, x + 12, 428, 112, 22, [{"text": name, "size": 13.5, "bold": True, "color": TEXT, "line": 1.0}])
        add_text(s, x + 12, 454, 112, 24, [{"text": sup + " images", "size": 13, "color": MUTED, "line": 1.0}])
    add_text(s, 650, 502, 570, 22, [{"text": "Scene classes and support in the 3,130 evaluated test records.",
                                       "size": 12.5, "color": FAINT, "line": 1.1}])
    conclusion_bar(s, 592, "One model, one pass: presence flags, boxes and a scene label in text that software can parse — "
                           "evaluated on 3,130 held-out images.")


def slide_05_audit(prs):
    s = content_slide(prs, "01  ·  DATA AUDIT", "What the D-Fire audit found — and how the evaluation was made honest", 5)
    kpis = [
        ("21,527", "images in the D-Fire copy", "294 malformed excluded; 21,233 usable"),
        ("3,130", "test records evaluated", "98 of 3,228 exceed 2,048-token prompt"),
        ("537 / 673", "events spanning splits", "folder layout; 0 under list split"),
        ("2,141", "leak-free test images", "no train/val frame within dHash 1"),
    ]
    for i, (v, lab, sub) in enumerate(kpis):
        x = 60 + i * 294
        add_card(s, x, 146, 278, 96, fill=LIGHT2, line=LINE)
        add_text(s, x + 14, 154, 250, 40, [{"text": v, "size": 30, "bold": True, "color": PRIMARY, "line": 1.0}])
        add_text(s, x + 14, 194, 250, 20, [{"text": lab, "size": 13.5, "bold": True, "color": TEXT, "line": 1.0}])
        add_text(s, x + 14, 214, 250, 22, [{"text": sub, "size": 11, "color": MUTED, "line": 1.12}])

    rows = [
        ["Item", "Value"],
        ["Images in the copy", "21,527"],
        ["Usable after annotation check", "21,233 (294 excluded)"],
        ["Train / validation / test (usable)", "14,843 / 3,162 / 3,228"],
        ["Test records evaluated", "3,130"],
        ["Leak-free test subset", "2,141"],
        ["Events spanning splits", "537 folder layout vs 0 list split"],
        ["Exact duplicate groups", "0"],
    ]
    add_table(s, 60, 264, [330, 320], rows, row_h=36, header_h=38, font=16, header_font=15.5,
              aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT], name="audit table")

    add_card(s, 740, 264, 480, 270, fill=WHITE, line=LINE)
    add_text(s, 760, 276, 440, 26, [{"text": "Two conflicting partitions", "size": 18, "bold": True, "color": PRIMARY,
                                       "line": 1.0}])
    add_text(s, 760, 308, 440, 96, [
        {"text": "The folder layout and the list files disagree: under the folder layout 537 of 673 events appear in "
                 "more than one split; the list split keeps every event in one split, so the project uses it.",
         "size": 13.5, "color": TEXT, "line": 1.34},
    ], name="audit card text 1")
    add_rect(s, 760, 412, 440, 1, fill=LINE2)
    add_text(s, 760, 424, 440, 96, [
        {"text": "Fixed cameras repeat frames across events: 1,636 test images have a cross-split near-duplicate at "
                 "dHash ≤ 5; the leak-free subset keeps only test images with no train/val frame within distance 1.",
         "size": 13.5, "color": TEXT, "line": 1.34},
    ], name="audit card text 2")
    conclusion_bar(s, 592, "The event-aware split removes a known leakage path before any model is trained; the leak-free "
                           "subset then measures how much remains.")


def slide_06_section(prs):
    section_slide(prs, "02", "Method and headline result", [
        "QLoRA on a 2B model: 8.7M trainable parameters language-only, 11.9M with the vision tower",
        "Main test table: 0.438 → 0.933 scene accuracy at 98.7% schema validity",
        "Where it still errs: fire-only scenes, box localisation and per-image latency",
    ], 6)


def slide_07_method(prs):
    s = content_slide(prs, "02  ·  METHOD", "QLoRA on a 2B model: a small, reproducible recipe", 7)
    s.shapes.add_picture(str(ASSETS / "fig_architecture.png"), px(60), px(150), width=px(620), height=px(337))
    add_text(s, 60, 496, 620, 36, [{"text": "Data → Qwen3-VL-2B (4-bit) → LoRA r = 8 on language layers, optionally on the "
                                            "vision tower → JSON report.", "size": 12.5, "color": FAINT, "line": 1.25}])
    rows = [
        ["Setting", "Value"],
        ["Base model", "Qwen3-VL-2B-Instruct, 4-bit quantised"],
        ["Adaptation", "LoRA r = 8, alpha = 16, all linear layers"],
        ["Trainable params", "8.72M language-only; 11.86M vision+language (3.15M vision, 192 tensors)"],
        ["Data and schedule", "1 epoch, 1,837 steps, 14,696 examples, lr 2e-4, seed 3407"],
        ["Hardware", "RTX 5070 Laptop, 8.55 GB; peak allocated 5.08 GB"],
        ["Training time", "107 min language-only; 163–165 min vision+language (2 seeds; see slide 19)"],
    ]
    add_table(s, 720, 150, [140, 370], rows, row_h=48, header_h=40, font=14.5, header_font=14.5,
              aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT], name="method table")
    add_card(s, 60, 540, 1160, 40, fill=LIGHT2, line=LINE)
    add_text(s, 76, 540, 1128, 40, [{"text": "Protocol: every model sees the same 3,130 test records and the same instruction "
                                              "prompt; boxes are matched one-to-one at IoU 0.5; intervals are 95% bootstrap over images.",
                                       "size": 13.5, "color": MUTED, "line": 1.15}], anchor=MSO_ANCHOR.MIDDLE)
    conclusion_bar(s, 592, "An 11.9M-parameter adapter — 0.6% of the base model — turns a general VLM into a schema-valid "
                           "fire/smoke reporter on one 8 GB laptop GPU.")


def slide_08_main(prs):
    s = content_slide(prs, "02  ·  MAIN RESULT", "Main results on the 3,130-image test set", 8)
    rows = [
        ["Model", "Scene accuracy (95% CI)", "Macro-F1 (95% CI)", "Fire recall", "Smoke recall", "Fire boxes P/R @0.5", "Schema-valid"],
        ["Base (zero-shot)", "0.438 [0.421, 0.456]", "0.291 [0.273, 0.308]", "0.135", "0.108", "0.006 / 0.001", "53.9%"],
        ["Language LoRA r8", "0.892 [0.881, 0.903]", "0.824 [0.802, 0.845]", "0.905", "0.887", "0.461 / 0.365", "97.9%"],
        ["Vision+language LoRA", "0.933 [0.924, 0.941]", "0.882 [0.862, 0.899]", "0.924", "0.940", "0.619 / 0.513", "98.7%"],
        ["YOLO26n detector, tuned", "0.927 [0.917, 0.936]", "0.867 [0.847, 0.886]", "0.950", "0.951", "0.541 / 0.721", "no text"],
    ]
    add_table(s, 60, 148, [210, 200, 200, 105, 115, 180, 150], rows, row_h=46, header_h=48, font=15.5,
              header_font=14.5, highlight_rows=(3,), bold_rows=(3,), name="main table")
    add_text(s, 60, 392, 1160, 20, [{"text": "Boxes: one-to-one at IoU 0.5, not mAP. YOLO26n: threshold tuned on validation (0.15); "
                                             "at the default 0.25 it scores 0.924.",
                                      "size": 12.5, "color": FAINT, "line": 1.1}])
    cards = [
        ("+49.5 pp", "over the zero-shot model", "Paired +0.4949 [0.477, 0.513]; exact McNemar p ≈ 0"),
        ("+4.15 pp", "from adapting the vision tower", "Paired +0.0415 [0.032, 0.051], p = 8.8e-18"),
        ("98.7%", "schema-valid outputs", "53.9% zero-shot; hallucinated-class images 600 → 90"),
    ]
    for i, (v, lab, sub) in enumerate(cards):
        x = 60 + i * 392
        add_card(s, x, 428, 376, 128, fill=LIGHT2, line=LINE)
        add_text(s, x + 18, 438, 340, 50, [{"text": v, "size": 38, "bold": True, "color": PRIMARY, "line": 1.0}])
        add_text(s, x + 18, 490, 340, 22, [{"text": lab, "size": 15, "bold": True, "color": TEXT, "line": 1.0}])
        add_text(s, x + 18, 514, 340, 34, [{"text": sub, "size": 12.5, "color": MUTED, "line": 1.2}])
    conclusion_bar(s, 592, "Fine-tuning works, and the vision tower is where the last 4 points come from; the detector is a "
                           "serious accuracy peer but returns no structured text.")


def slide_09_errors(prs):
    s = content_slide(prs, "02  ·  ERROR PROFILE", "Where the best model still fails", 9)
    s.shapes.add_picture(str(ASSETS / "fig_scene_results.png"), px(60), px(150), width=px(640), height=px(284))
    add_text(s, 60, 440, 640, 36, [{"text": "Confusion matrix (left) and matched-box precision/recall at IoU 0.5 (right), "
                                            "vision+language model, n = 3,130.", "size": 12.5, "color": FAINT, "line": 1.2}])
    add_card(s, 60, 482, 640, 86, fill=LIGHT2, line=LINE)
    add_text(s, 78, 492, 606, 68, [{"text": "Fire-only is 144 of 3,130 images (4.6%) yet the weakest class: 53 missed. "
                                            "The model rarely invents a scene — recall on “neither” is 0.989.", "size": 14.5,
                                     "color": TEXT, "line": 1.3}])
    rows = [
        ["Scene class", "Support", "Recall", "F1"],
        ["fire_only", "144", "0.632", "0.719"],
        ["smoke_only", "943", "0.911", "0.934"],
        ["fire_and_smoke", "582", "0.904", "0.895"],
        ["neither", "1,461", "0.989", "0.979"],
    ]
    add_table(s, 730, 150, [190, 110, 100, 90], rows, row_h=40, header_h=40, font=15.5, header_font=15,
              highlight_rows=(1,), bold_rows=(1,), name="per-class table")
    add_text(s, 730, 362, 490, 160, [
        {"text": "Boxes: fire precision / recall 0.62 / 0.51, smoke 0.79 / 0.71 at IoU 0.5. The model emits decimal box "
                 "coordinates, not confidence scores, so it has no mAP.", "size": 14, "color": TEXT, "line": 1.32, "after": 8},
        {"text": "Latency: median 5.87 s and 95th percentile 18.7 s per image on a 40-image single-image probe "
                 "(10.3 tokens/s, peak generation memory 2.82 GB).", "size": 14, "color": TEXT, "line": 1.32},
    ], name="errors right text")
    conclusion_bar(s, 592, "Scene labels are close to solved except fire-only (recall 0.632); box localisation and per-image "
                           "latency are the open gaps.")


def slide_10_section(prs):
    section_slide(prs, "03", "Six contributions in evidence", [
        "C1 recipe for schema-valid reporting  ·  C2 vision-tower adaptation  ·  C3 detector head-to-head",
        "C4 split-leakage audit  ·  C5 seed and decoding noise floor  ·  C6 practical limits",
        "Each claim below is tied to a saved metric file and a paired comparison",
    ], 10)


def slide_11_overview(prs):
    s = content_slide(prs, "03  ·  OVERVIEW", "Six contributions, ordered from strongest to most preliminary", 11)
    rows = [
        ["#", "Contribution", "Key evidence (test set)", "Status"],
        ["C1", "A small, reproducible recipe turns a 2B VLM into a schema-valid structured reporter on one 8 GB GPU",
         "Base 0.438 → 0.933 accuracy; schema-valid 53.9% → 98.7%; 11.9M trainable parameters", "Core result"],
        ["C2", "Adapting the vision tower is the largest gain after fine-tuning itself",
         "+4.15 pp accuracy, +5.77 pp macro-F1, +13.9 pp fire-only recall; paired p = 8.8e-18", "Supported"],
        ["C3", "Head-to-head with a fine-tuned YOLO26n on the same 3,130 records",
         "Scene 0.933 vs 0.924 untuned, 0.927 tuned (n.s.); detector ≈330× faster, box F1 0.62 vs 0.56", "Comparison"],
        ["C4", "Split leakage in D-Fire is real but modest",
         "537/673 events span splits in the folder layout; inflation ≈ 1.3 pp; unseen difference n.s.", "Caution"],
        ["C5", "An honest noise floor for VLM evaluation",
         "3 seeds: 0.927 ± 0.011; seed 2025 −1.92 pp; greedy decoding flips ~4–6% of labels", "Rigour"],
        ["C6", "Practical limits mapped",
         "512 px costs −2.4 pp accuracy and −11.8 pp fire-only recall; fire-only recall 0.632; 5.9 s/image", "Limits"],
    ]
    add_table(s, 60, 148, [52, 400, 560, 148], rows, row_h=58, header_h=40, font=14.5, header_font=14.5,
              aligns=[PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER], first_col_bold=True,
              name="contributions table")
    conclusion_bar(s, 592, "Each claim is tied to a saved metric file; none rests on a single number without a paired "
                           "interval or an explicit caveat.")


def slide_12_c1(prs):
    s = content_slide(prs, "03  ·  CONTRIBUTION C1", "C1 — Format compliance is most of the gap, but not all of it", 12)
    add_text(s, 60, 150, 490, 400, [
        {"text": "The zero-shot model rarely fails to produce JSON (98.4% parses), but only 53.9% of its answers satisfy "
                 "the schema: wrong field types, missing boxes, classes outside {fire, smoke}. Counting those as wrong "
                 "gives 0.438 scene accuracy.", "size": 15.5, "color": TEXT, "line": 1.36, "after": 12},
        {"text": "Restricting the comparison to images where both models produced a valid answer isolates perception: "
                 "the base model is right on 0.816 of those images, the adapted model on 0.968 — a paired +0.152 "
                 "[0.134, 0.171], exact McNemar p = 1.2e-61 (n = 1,680).", "size": 15.5, "color": TEXT, "line": 1.36, "after": 12},
        {"text": "Fine-tuning fixes the format first and scene understanding second; the vision tower then adds another "
                 "+4.15 pp on top of the language-only adapter.", "size": 15.5, "color": TEXT, "line": 1.36},
    ], name="c1 text")
    rows = [
        ["Model", "Schema-valid", "Acc (all)", "Acc (valid)", "F1 (valid)"],
        ["Base (zero-shot)", "53.9%", "0.438", "0.813", "0.456"],
        ["Language LoRA", "97.8%", "0.892", "0.912", "0.839"],
        ["Vision+language LoRA", "98.7%", "0.933", "0.945", "0.892"],
        ["YOLO26n detector", "100%", "0.924", "0.924", "0.864"],
    ]
    add_table(s, 580, 150, [220, 130, 100, 110, 100], rows, row_h=42, header_h=42, font=15, header_font=14,
              highlight_rows=(3,), bold_rows=(3,), name="valid-only table")
    add_card(s, 580, 392, 300, 130, fill=LIGHT2, line=LINE)
    add_text(s, 596, 404, 270, 26, [{"text": "Valid-only gain", "size": 14, "bold": True, "color": MUTED, "line": 1.0}])
    add_text(s, 596, 432, 270, 46, [{"text": "+0.152", "size": 38, "bold": True, "color": PRIMARY, "line": 1.0}])
    add_text(s, 596, 482, 270, 34, [{"text": "[0.134, 0.171], p = 1.2e-61, n = 1,680", "size": 12.5, "color": MUTED, "line": 1.15}])
    add_card(s, 900, 392, 320, 130, fill=LIGHT2, line=LINE)
    add_text(s, 916, 404, 290, 26, [{"text": "Hallucinated-class images", "size": 14, "bold": True, "color": MUTED, "line": 1.0}])
    add_text(s, 916, 432, 290, 46, [{"text": "600 → 90", "size": 34, "bold": True, "color": PRIMARY, "line": 1.0}])
    add_text(s, 916, 482, 290, 34, [{"text": "base → vision+language; schema failures 1,443 → 40", "size": 12.5, "color": MUTED, "line": 1.15}])
    conclusion_bar(s, 592, "The unadapted model is a weak perception model, not only a bad formatter; the final model is "
                           "ahead on both counts.")


def slide_13_c2(prs):
    s = content_slide(prs, "03  ·  CONTRIBUTION C2", "C2 — Adapting the vision tower is the largest gain after fine-tuning", 13)
    kpis = [
        ("+4.15 pp", "scene accuracy", "0.892 → 0.933"),
        ("+5.77 pp", "macro-F1", "0.824 → 0.882"),
        ("+13.9 pp", "fire-only recall", "0.493 → 0.632"),
        ("8.8e-18", "McNemar p", "paired +0.0415 [0.032, 0.051]"),
    ]
    for i, (v, lab, sub) in enumerate(kpis):
        x = 60 + i * 294
        add_card(s, x, 146, 278, 92, fill=LIGHT2, line=LINE)
        add_text(s, x + 14, 152, 250, 42, [{"text": v, "size": 32, "bold": True, "color": PRIMARY, "line": 1.0}])
        add_text(s, x + 14, 194, 250, 20, [{"text": lab, "size": 13.5, "bold": True, "color": TEXT, "line": 1.0}])
        add_text(s, x + 14, 214, 250, 20, [{"text": sub, "size": 11.5, "color": MUTED, "line": 1.0}])

    rows = [
        ["Metric", "Language LoRA", "Vision+language LoRA", "Change"],
        ["Scene accuracy", "0.892", "0.933", "+4.15 pp"],
        ["Macro-F1", "0.824", "0.882", "+5.77 pp"],
        ["Fire-only recall", "0.493", "0.632", "+13.9 pp"],
        ["Fire boxes P/R @0.5", "0.461 / 0.365", "0.619 / 0.513", "+0.16 / +0.15"],
        ["Smoke boxes P/R @0.5", "0.715 / 0.619", "0.792 / 0.709", "+0.08 / +0.09"],
        ["Schema-valid outputs", "97.8%", "98.7%", "+0.9 pp"],
        ["Trainable parameters", "8.72M", "11.86M", "+3.15M vision"],
    ]
    add_table(s, 60, 258, [230, 170, 190, 160], rows, row_h=38, header_h=40, font=14.5, header_font=14,
              name="c2 table")
    add_card(s, 830, 258, 390, 304, fill=WHITE, line=LINE)
    add_text(s, 850, 270, 350, 26, [{"text": "Why it matters", "size": 18, "bold": True, "color": PRIMARY, "line": 1.0}])
    add_text(s, 850, 302, 350, 250, [
        {"text": "Only 192 of the 11.9M trainable parameters sit in the vision tower (3.15M), yet they move fire-only "
                 "recall by 13.9 pp — the class where language-only adaptation stalls.", "size": 14, "color": TEXT,
         "line": 1.32, "after": 10},
        {"text": "Consistent across seeds: the three vision+language seeds score 0.933, 0.933 and 0.914, all above the "
                 "language-only 0.892 and its repeat 0.898.", "size": 14, "color": TEXT, "line": 1.32, "after": 10},
        {"text": "Leak-free subset: +2.85 pp [1.77, 3.97], p = 6.3e-7 — the gain is not a near-duplicate artefact.",
         "size": 14, "color": TEXT, "line": 1.32},
    ], name="c2 why card")
    conclusion_bar(s, 592, "Language-only adaptation learns the report format; adapting the vision tower teaches the model "
                           "to see fire, not just describe it.")


def slide_14_c3(prs):
    s = content_slide(prs, "03  ·  CONTRIBUTION C3", "C3 — Head-to-head with a fine-tuned YOLO26n", 14)
    rows = [
        ["Metric", "VLM vision+language", "YOLO default", "YOLO tuned", "Reading"],
        ["Scene accuracy (95% CI)", "0.933 [0.924, 0.941]", "0.924 [0.914, 0.932]", "0.927 [0.917, 0.936]",
         "vs tuned +0.67 pp, n.s. (p = 0.21); leak-free +1.59 pp (p = 0.018)"],
        ["Macro-F1", "0.882", "0.864", "0.867", "VLM +1.5 pp; CI includes 0 on the full set"],
        ["Fire-only recall", "0.632", "0.722", "0.667", "Detector +9.0 pp default; +3.5 pp tuned, n.s."],
        ["Boxes P/R @IoU 0.5 fire / smoke", "0.62/0.51 · 0.79/0.71", "0.66/0.65 · 0.75/0.75", "0.54/0.72 · 0.65/0.79",
         "Tuned: fire precision drops below VLM, recall rises (F1 0.62 vs 0.56)"],
        ["Median latency / image", "5.87 s (probe)", "0.018 s", "0.018 s", "Detector ≈ 330× faster"],
        ["Structured text output", "Yes — JSON", "No", "No", "The VLM's distinct capability"],
        ["YOLO mAP50 / mAP50-95", "n/a — no scores", "0.723 / 0.394", "same", "Detection metric; not comparable to scene accuracy"],
    ]
    add_table(s, 60, 146, [190, 180, 170, 170, 450], rows, row_h=44, header_h=42, font=14, header_font=14,
              row_heights=[48, 40, 40, 48, 40, 40, 44],
              aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.LEFT], name="c3 table")
    add_text(s, 60, 498, 1160, 40, [{"text": "YOLO26n: 60 epochs (imgsz 640, batch 16, 4.3 h) on the same event-aware split. "
                                              "Tuned row: threshold 0.15 chosen on validation, test scored once; default row: "
                                              "original 0.25. VLM latency: 40-image single-image probe.",
                                       "size": 12.5, "color": FAINT, "line": 1.2}])
    conclusion_bar(s, 592, "After threshold tuning the detector is an accuracy peer (0.927 vs 0.933, n.s.); it stays ≈330× "
                           "faster and is the only one with mAP — but only the VLM returns a structured report in one pass.")


def slide_15_c4(prs):
    s = content_slide(prs, "03  ·  CONTRIBUTION C4", "C4 — Split leakage is real, but modest", 15)
    s.shapes.add_picture(str(ASSETS / "fig_leakage.png"), px(60), px(156), width=px(620), height=px(238))
    add_text(s, 60, 402, 620, 36, [{"text": "Leaky (folder-split) vs clean (event-aware) model, on the subset seen during "
                                             "leaky training and on the unseen subset.", "size": 12.5, "color": FAINT, "line": 1.2}])
    add_card(s, 60, 446, 620, 118, fill=LIGHT2, line=LINE)
    add_text(s, 78, 456, 584, 100, [
        {"text": "Folder layout: 537 of 673 events span splits; list split: 0. Training on the folder layout adds about "
                 "1.3 pp overall accuracy, concentrated on images the leaky model had already seen (p = 6.1e-4); on "
                 "unseen images the difference is not significant (p = 0.52).", "size": 14, "color": TEXT, "line": 1.3},
    ], name="c4 card")
    rows = [
        ["Subset", "n", "Clean", "Leaky", "Clean − leaky [95% CI]"],
        ["Seen by leaky model", "2,402", "0.882", "0.896", "−0.0137 [−0.0216, −0.0062]"],
        ["Unseen by both", "728", "0.923", "0.929", "−0.0055 [−0.0179, +0.0082]"],
        ["Full test set", "3,130", "0.892", "0.904", "leaky +1.3 pp overall"],
    ]
    add_table(s, 720, 150, [140, 60, 75, 75, 210], rows, row_h=46, header_h=44, font=14, header_font=13.5,
              aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER], name="c4 table")
    add_text(s, 720, 348, 500, 110, [
        {"text": "The clean and leaky models differ only in their training split: same base model, same LoRA rank, same "
                 "schedule, same 3,130 test records. The leaky model was trained on 13,712 examples (1,714 steps) and the "
                 "clean model on 14,696 (1,837 steps).", "size": 14, "color": TEXT, "line": 1.32},
    ], name="c4 note")
    conclusion_bar(s, 592, "The event-aware split was the right default: leakage inflates about 1.3 pp, not the headline "
                           "result.")


def slide_16_c5(prs):
    s = content_slide(prs, "03  ·  CONTRIBUTION C5", "C5 — An honest noise floor: seeds and greedy decoding", 16)
    rows = [
        ["Seed", "Accuracy", "Macro-F1", "Fire-only recall", "Leak-free acc."],
        ["3407", "0.933", "0.882", "0.632", "0.925"],
        ["1234", "0.933", "0.885", "0.618", "0.921"],
        ["2025", "0.914", "0.857", "0.535", "0.904"],
        ["Mean ± sd", "0.927 ± 0.011", "0.875 ± 0.015", "—", "0.917 ± 0.011"],
    ]
    add_table(s, 60, 148, [120, 130, 120, 130, 120], rows, row_h=40, header_h=42, font=15, header_font=14,
              highlight_rows=(4,), bold_rows=(4,), name="seeds table")
    add_text(s, 60, 356, 560, 20, [{"text": "Vision+language model, three training seeds, n = 3,130.", "size": 12.5,
                                      "color": FAINT, "line": 1.0}])
    add_text(s, 60, 388, 560, 180, [
        {"text": "Seed 2025 is 1.92 pp below seed 3407 (paired −0.0192 [−0.0272, −0.0109], p = 3.7e-6); seed 1234 is "
                 "indistinguishable from seed 3407 (−0.06 pp, p = 0.93).", "size": 14.5, "color": TEXT, "line": 1.34, "after": 10},
        {"text": "The language-only repeat moved +0.64 pp (p = 0.045). Seed spread is real and belongs next to the "
                 "headline: the honest summary is 0.927 ± 0.011, not a single 0.933.", "size": 14.5, "color": TEXT, "line": 1.34},
    ], name="c5 left text")

    rows2 = [
        ["Agreement with saved evaluation (300 images)", "Single repeat", "Batched re-run"],
        ["Same scene label and flags", "94.3%", "96.0%"],
        ["Identical output text", "37.3%", "81.3%"],
        ["Same object count", "95.7%", "98.3%"],
        ["Median box IoU vs saved", "0.950", "1.000"],
    ]
    add_table(s, 660, 148, [290, 135, 135], rows2, row_h=40, header_h=42, font=14.5, header_font=13.5,
              name="decoding table")
    add_text(s, 660, 368, 560, 20, [{"text": "Greedy decoding, language-only model, 300 stratified images (75 per class).",
                                       "size": 12.5, "color": FAINT, "line": 1.0}])
    add_text(s, 660, 400, 560, 160, [
        {"text": "Greedy decoding flips roughly 4–6% of scene labels under batching or a re-run, and only 37% of texts "
                 "are identical when the same image is generated again one at a time.", "size": 14.5, "color": TEXT,
         "line": 1.34, "after": 10},
        {"text": "Both the seed spread (sd 1.1 pp) and the vision-tower gain (+4.15 pp) are small enough that paired "
                 "tests and repeat seeds are required — single-run differences under ~4 pp should not be over-read.",
         "size": 14.5, "color": TEXT, "line": 1.34},
    ], name="c5 right text")
    conclusion_bar(s, 592, "Report intervals over test images and seed spread over training runs: with three seeds the "
                           "headline is 0.927 ± 0.011.")


def slide_17_c6(prs):
    s = content_slide(prs, "03  ·  CONTRIBUTION C6", "C6 — Practical limits: resolution, fire-only scenes, latency", 17)
    cards = [
        ("512-pixel images", "−2.4 pp", "scene accuracy", [
            "Macro-F1 0.824 → 0.772; fire-only recall 0.493 → 0.375; boxes 0.46/0.37 → 0.46/0.34.",
            "Training 77 vs 107 min (−28%), peak 4.67 vs 4.80 GB: little memory saved, clear accuracy lost."]),
        ("Fire-only scenes", "0.632", "recall, weakest class", [
            "Smoke-only 0.911, both 0.904, neither 0.989; 144 images, 53 missed.",
            "The detector beats the VLM on this class: 0.722 vs 0.632 recall."]),
        ("Latency and localisation", "5.87 s", "median per image", [
            "95th percentile 18.7 s; 10.3 tokens/s; 2.82 GB peak generation memory.",
            "Boxes P/R 0.62/0.51 fire, 0.79/0.71 smoke; no confidence scores, so no mAP."]),
    ]
    for i, (title, value, vlabel, lines) in enumerate(cards):
        x = 60 + i * 392
        add_card(s, x, 146, 376, 226, fill=WHITE, line=LINE)
        add_text(s, x + 18, 158, 340, 26, [{"text": title, "size": 17, "bold": True, "color": PRIMARY, "line": 1.0}])
        add_text(s, x + 18, 190, 340, 46, [{"text": value, "size": 36, "bold": True, "color": TEXT, "line": 1.0}])
        add_text(s, x + 18, 236, 340, 20, [{"text": vlabel, "size": 13, "bold": True, "color": MUTED, "line": 1.0}])
        paras = [{"text": t, "size": 12.5, "color": TEXT, "line": 1.28, "after": 6} for t in lines]
        add_text(s, x + 18, 260, 340, 104, paras, name=f"c6 card {i}")

    add_card(s, 60, 388, 1160, 170, fill=LIGHT2, line=LINE)
    add_text(s, 78, 400, 540, 26, [{"text": "What the limits mean for use", "size": 17, "bold": True, "color": PRIMARY,
                                      "line": 1.0}])
    add_text(s, 78, 432, 540, 112, [
        {"text": "At about 6 s per image the model is a triage or audit tool, not a real-time detector: 1,000 images is "
                 "roughly 1.6 hours on one laptop GPU. Pair it with a detector for boxes and use it for the structured "
                 "description, which the detector cannot produce.", "size": 14, "color": TEXT, "line": 1.32},
    ], name="c6 meaning")
    add_text(s, 660, 400, 540, 26, [{"text": "Not yet measured", "size": 17, "bold": True, "color": PRIMARY, "line": 1.0}])
    add_text(s, 660, 432, 540, 112, [
        {"text": "Images from cameras outside D-Fire; hard negatives (fog, steam, dust, sunset); threshold-tuned detector "
                 "comparison; a single-image protocol evaluation of the final model; calibration of the confidence-free "
                 "outputs.", "size": 14, "color": TEXT, "line": 1.32},
    ], name="c6 not measured")
    conclusion_bar(s, 592, "Useful where a structured, checkable report matters more than milliseconds; not a replacement "
                           "for a detector.")


def slide_18_section(prs):
    section_slide(prs, "04", "Limits, robustness and next steps", [
        "What a reviewer attacks: format confound, seed variance, protocol mismatch, timing anomaly, untuned detector, no external set",
        "What the reviewer-fix programme has already closed — and what it changed",
        "What remains before the claim is field-ready",
    ], 18)


def slide_19_v2(prs):
    s = content_slide(prs, "04  ·  ROBUSTNESS", "The reviewer-fix programme: status and what each fix changed", 19)
    rows = [
        ["Attack", "Status", "Result / effect"],
        ["A  Format vs perception", {"text": "Done", "color": PRIMARY, "bold": True},
         "Base 0.813 accuracy among valid outputs vs 0.945 vision+language; paired valid-only +0.152 [0.134, 0.171], p = 1.2e-61"],
        ["B  Seed variance", {"text": "Done — 3 seeds", "color": PRIMARY, "bold": True},
         "0.933 / 0.933 / 0.914 → mean 0.927 ± 0.011; seed 2025 −1.92 pp (p = 3.7e-6); headline becomes 0.927 ± 0.011"],
        ["C  Single-image protocol", {"text": "Done — 3,130 images", "color": PRIMARY, "bold": True},
         "Single-image accuracy 0.933 [0.924, 0.941]; paired vs batched −0.1 pp [−0.3, +0.2], p = 0.80 — protocol is not a confound"],
        ["D  Training-time anomaly", {"text": "Done — retime run", "color": PRIMARY, "bold": True},
         "Retime of the language-only run: 87.4 min vs 106.9 / 109.7 min; vision seeds 164.5 / 162.8 vs 19.6 min (same 1,837 steps, 1.30e17 FLOPs) — the 19.6-min run is an outlier; no speed claim"],
        ["E  Detector threshold", {"text": "Done — tuned on validation", "color": PRIMARY, "bold": True},
         "Threshold 0.15 chosen on validation; test accuracy 0.927 [0.917, 0.936], macro-F1 0.867; vs VLM +0.67 pp [−0.38, +1.63], p = 0.21 — accuracy parity"],
        ["F  External set + audit", {"text": "Partly done", "color": AMBER, "bold": True},
         "100-image audit sheet exported (60 random + 40 model errors); human verdicts and external / hard-negative set still open"],
    ]
    add_table(s, 60, 148, [230, 170, 760], rows, row_h=52, header_h=40, font=14, header_font=14,
              row_heights=[50, 50, 50, 56, 56, 50], aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
              first_col_bold=True, name="v2 table")
    conclusion_bar(s, 592, "Three fixes changed the headline (A reframed it; B widened the interval to 0.927 ± 0.011; E "
                           "made the detector an accuracy peer), C closed a protocol objection, D dissolved an anomaly, F is open.")


def slide_20_conclusions(prs):
    s = content_slide(prs, "04  ·  CONCLUSIONS", "What the project establishes", 20)
    blocks = [
        ("01", "A reproducible recipe",
         "4-bit Qwen3-VL-2B + LoRA r = 8 (11.9M parameters) on one 8 GB laptop GPU: 1 epoch, 87–165 min, 0.933 scene "
         "accuracy and 98.7% schema-valid on 3,130 test images."),
        ("02", "The vision tower matters",
         "+4.15 pp accuracy, +5.77 pp macro-F1 and +13.9 pp fire-only recall over language-only adaptation; paired "
         "p = 8.8e-18; consistent across seeds at 0.927 ± 0.011."),
        ("03", "A detector remains the speed reference",
         "YOLO26n is ≈330× faster and better on fire boxes (F1 0.62 vs 0.56); with its threshold tuned on validation "
         "it matches scene accuracy (0.927 vs 0.933, n.s.) — only the VLM returns structured text in one pass."),
        ("04", "The evaluation is honest about its floor",
         "537/673 events leak under folder splits (≈1.3 pp inflation); greedy decoding flips 4–6% of labels; seed "
         "spread is 1.1 pp; fire-only recall (0.632) is the open weakness."),
    ]
    for i, (num, title, text) in enumerate(blocks):
        x = 60 + (i % 2) * 588
        y = 148 + (i // 2) * 196
        add_card(s, x, y, 572, 180, fill=WHITE, line=LINE)
        add_text(s, x + 20, y + 16, 54, 40, [{"text": num, "size": 30, "bold": True, "color": PRIMARY, "line": 1.0}])
        add_text(s, x + 82, y + 18, 470, 30, [{"text": title, "size": 19, "bold": True, "color": TEXT, "line": 1.1}])
        add_text(s, x + 20, y + 62, 530, 104, [{"text": text, "size": 14.5, "color": TEXT, "line": 1.34}],
                 name=f"conclusion block {i}")
    conclusion_bar(s, 592, "A 2B vision-language model with an 11.9M-parameter adapter is a credible structured fire/smoke "
                           "reporter on D-Fire; field use needs external images, hard negatives and a detector for boxes.")


def slide_21_thanks(prs):
    s = new_slide(prs, bg=DEEP)
    add_text(s, 60, 200, 900, 80, [{"text": "Thank you", "size": 60, "bold": True, "color": WHITE, "line": 1.0}])
    add_rect(s, 60, 300, 80, 3, fill=MID)
    add_text(s, 60, 326, 1000, 34, [{"text": "Questions and discussion", "size": 22, "color": PALE, "line": 1.1}])
    add_text(s, 60, 420, 1120, 80, [
        {"text": "0.933 scene accuracy  ·  98.7% schema-valid  ·  11.9M trainable parameters  ·  3 seeds at 0.927 ± 0.011  ·  tuned YOLO 0.927",
         "size": 19, "bold": True, "color": WHITE, "line": 1.3},
    ], name="thanks key line")
    add_text(s, 60, 660, 1000, 24, [{"text": "ForFire Research Project  ·  D-Fire + Qwen3-VL-2B-Instruct  ·  December 2026",
                                       "size": 13, "color": RGBColor(0x9F, 0xB6, 0xDC), "line": 1.0}])


def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name in ("fig_architecture.png", "fig_scene_results.png", "fig_leakage.png"):
        src = ROOT / "paper" / "figures" / name
        if src.is_file() and not (ASSETS / name).is_file():
            shutil.copyfile(src, ASSETS / name)

    prs = Presentation()
    prs.slide_width = px(1280)
    prs.slide_height = px(720)

    builders = [
        slide_01_cover, slide_02_contents, slide_03_section, slide_04_task, slide_05_audit,
        slide_06_section, slide_07_method, slide_08_main, slide_09_errors, slide_10_section,
        slide_11_overview, slide_12_c1, slide_13_c2, slide_14_c3, slide_15_c4, slide_16_c5,
        slide_17_c6, slide_18_section, slide_19_v2, slide_20_conclusions, slide_21_thanks,
    ]
    for fn in builders:
        fn(prs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    print(f"wrote {OUT} ({len(prs.slides)} slides)")
    if WARNINGS:
        print(f"{len(WARNINGS)} layout warnings:")
        for w in WARNINGS:
            print("  -", w)
    else:
        print("no layout warnings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
