# -*- coding: utf-8 -*-
"""
Generate a 2-slide PowerPoint (.pptx) matching the exact clean light-theme style of the teammate's slides:
- Slide 1: What we borrowed from each of the 6 Core Papers [P1]–[P6] & What we improved
- Slide 2: Architecture Blueprint Mapping [P1]–[P6] directly onto our proposed system components
"""
import os
import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

sys.stdout.reconfigure(encoding="utf-8")

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank_layout = prs.slide_layouts[6]

# Palette matching teammate's clean slide style
C_BG = RGBColor(248, 250, 252)
C_WHITE = RGBColor(255, 255, 255)
C_NAVY = RGBColor(15, 23, 42)
C_SLATE = RGBColor(71, 85, 105)
C_BORDER = RGBColor(203, 213, 225)

C_BLUE = RGBColor(37, 99, 235)
C_BLUE_BG = RGBColor(239, 246, 255)

C_PURPLE = RGBColor(124, 58, 237)
C_PURPLE_BG = RGBColor(245, 243, 255)

C_GREEN = RGBColor(5, 150, 105)
C_GREEN_BG = RGBColor(236, 253, 245)

C_RED = RGBColor(220, 38, 38)
C_RED_BG = RGBColor(254, 242, 242)

C_AMBER = RGBColor(217, 119, 6)
C_AMBER_BG = RGBColor(255, 251, 235)

FONT = "Tahoma"


def set_bg(slide, color=C_BG):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_clean_header(slide, category_text, title_text, page_str):
    # Top blue bar
    top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = C_BLUE
    top_bar.line.fill.background()

    # Category label
    tb_cat = slide.shapes.add_textbox(Inches(0.65), Inches(0.32), Inches(8.0), Inches(0.35))
    p_cat = tb_cat.text_frame.paragraphs[0]
    p_cat.text = category_text
    p_cat.font.name = FONT
    p_cat.font.size = Pt(13)
    p_cat.font.bold = True
    p_cat.font.color.rgb = C_BLUE

    # Main Title
    tb_title = slide.shapes.add_textbox(Inches(0.65), Inches(0.62), Inches(11.8), Inches(0.65))
    p_t = tb_title.text_frame.paragraphs[0]
    p_t.text = title_text
    p_t.font.name = FONT
    p_t.font.size = Pt(25)
    p_t.font.bold = True
    p_t.font.color.rgb = C_NAVY

    # Short blue underline bar (exact style from teammate's deck)
    u_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.28), Inches(0.85), Inches(0.05))
    u_bar.fill.solid()
    u_bar.fill.fore_color.rgb = C_BLUE
    u_bar.line.fill.background()

    # Footer page number
    tb_pg = slide.shapes.add_textbox(Inches(11.5), Inches(6.95), Inches(1.2), Inches(0.35))
    p_pg = tb_pg.text_frame.paragraphs[0]
    p_pg.text = page_str
    p_pg.font.name = FONT
    p_pg.font.size = Pt(11)
    p_pg.font.color.rgb = C_SLATE
    p_pg.alignment = PP_ALIGN.RIGHT


def add_paper_origin_card(slide, left, top, width, height, code_title, group_label,
                          borrowed_what, fixed_what, border_col, bg_col=C_WHITE):
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = bg_col
    card.line.color.rgb = border_col
    card.line.width = Pt(1.75)

    tb = slide.shapes.add_textbox(
        Inches(left + 0.16), Inches(top + 0.10), Inches(width - 0.32), Inches(height - 0.18)
    )
    tf = tb.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    r_title = p0.add_run()
    r_title.text = code_title + "  "
    r_title.font.name = FONT
    r_title.font.size = Pt(14.5)
    r_title.font.bold = True
    r_title.font.color.rgb = border_col

    r_grp = p0.add_run()
    r_grp.text = f"({group_label})"
    r_grp.font.name = FONT
    r_grp.font.size = Pt(11.5)
    r_grp.font.color.rgb = C_SLATE
    p0.space_after = Pt(4)

    p1 = tf.add_paragraph()
    p1.space_after = Pt(3)
    rb1 = p1.add_run()
    rb1.text = "✓ หยิบมาใช้: "
    rb1.font.name = FONT
    rb1.font.size = Pt(12.5)
    rb1.font.bold = True
    rb1.font.color.rgb = C_GREEN

    rb2 = p1.add_run()
    rb2.text = borrowed_what
    rb2.font.name = FONT
    rb2.font.size = Pt(12.5)
    rb2.font.color.rgb = C_NAVY

    p2 = tf.add_paragraph()
    rf1 = p2.add_run()
    rf1.text = "★ สิ่งที่เราแก้/ต่อยอด: "
    rf1.font.name = FONT
    rf1.font.size = Pt(12)
    rf1.font.bold = True
    rf1.font.color.rgb = C_BLUE

    rf2 = p2.add_run()
    rf2.text = fixed_what
    rf2.font.name = FONT
    rf2.font.size = Pt(12)
    rf2.font.color.rgb = C_SLATE


# ==============================================================================
# SLIDE 1: 6 CARDS — WHAT WE BORROWED FROM EACH OF THE 6 PAPERS [P1]–[P6]
# ==============================================================================
s1 = prs.slides.add_slide(blank_layout)
set_bg(s1)
add_clean_header(
    s1,
    "3 · การต่อยอดจากงานวิจัยที่เกี่ยวข้อง",
    "เราหยิบอะไรมาจากงานวิจัยหลักทั้ง 6 เรื่อง (P1–P6) และพัฒนาต่อยอดอย่างไร",
    "1 / 2"
)

# Row 1: P1, P2, P3
add_paper_origin_card(
    s1, 0.65, 1.50, 3.88, 2.25,
    "[P1] Dejavu (2013)", "DSP จุดพีคความถี่",
    "ใช้เป็น Classical Baseline อ้างอิงความเร็ว และพิสูจน์จุดอ่อนเมื่อเพลงถูกเปลี่ยนคีย์ (Pitch Shift)",
    "เปลี่ยนจากรหัสแฮชจุดพีคที่พังง่าย มาเป็นเวกเตอร์ต่อเนื่อง 128 มิติ + โครงสร้างดนตรี",
    border_col=C_SLATE
)

add_paper_origin_card(
    s1, 4.72, 1.50, 3.88, 2.25,
    "[P2] Chromaprint (2011)", "DSP คอร์ด 12 โน้ต",
    "ยืมแนวคิดการยุบความถี่ทุกออกเตฟเป็นโน้ต 12 เสียง (Chroma 12 มิติ) ที่ทนทานต่อ EQ และ MP3",
    "เพิ่ม Global Tuning (ชดเชยเพี้ยน Cents) และส่งเข้า Deep Metric Learning แทน Bit-Hash เดิม",
    border_col=C_BLUE, bg_col=C_BLUE_BG
)

add_paper_origin_card(
    s1, 8.80, 1.50, 3.88, 2.25,
    "[P3] PeakNetFP (2025)", "PointNet++ ยืดเวลา",
    "ใช้เป็น SOTA Neural Baseline ที่เก่งด้านการยืด-หดเวลา (Time-Stretch) เพื่อเปรียบเทียบ",
    "เสริมโครงสร้างคอร์ด (Chroma) + จังหวะ (Onset) เพื่อแก้จุดบอดเมื่อเจอ Pitch Shift ผสม EQ",
    border_col=C_PURPLE
)

# Row 2: P4, P5, P6
add_paper_origin_card(
    s1, 0.65, 3.92, 3.88, 2.25,
    "[P4] NMFP Triplet CNN (2025)", "Deep Metric",
    "ยืมโครงข่าย CNN สกัดเนื้อเสียง 128 มิติ (Frozen Backbone z_a), Triplet Loss และชุดข้อมูล FMA",
    "แช่แข็ง (Freeze) น้ำหนักเดิมไว้ไม่ให้เสียความแม่นยำเสียงปกติ แล้วเติมแขนงดนตรี + Gate",
    border_col=C_PURPLE, bg_col=C_PURPLE_BG
)

add_paper_origin_card(
    s1, 4.72, 3.92, 3.88, 2.25,
    "[P5] HashWave (2025)", "รวมหลายฟีเจอร์",
    "ยืมแนวคิดการรวม 'เนื้อเสียง + คอร์ดดนตรี (CQT Chroma)' เพื่อช่วยพยุงกันเมื่อฟีเจอร์หนึ่งพัง",
    "เปลี่ยนจากน้ำหนักคงที่ (Fixed Weight) เป็น Reliability Gate (คุม Low SD) และใช้ FAISS แทน DTW",
    border_col=C_GREEN, bg_col=C_GREEN_BG
)

add_paper_origin_card(
    s1, 8.80, 3.92, 3.88, 2.25,
    "[P6] AudioMarkBench (2024)", "เกณฑ์ทดสอบโจมตี",
    "ยืมกรอบแนวคิดการจำลองการโจมตีสัญญาณเสียงแบบผสมหลายชั้น (Compound Attacks)",
    "นำมาสร้างโปรโตคอลทดสอบ Unseen Compound Chains 3 ชุด (Chain A, B, C) สำหรับค้นหาเพลง",
    border_col=C_RED, bg_col=C_RED_BG
)

# Bottom summary bar
bot1 = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(6.32), Inches(12.03), Inches(0.60))
bot1.fill.solid()
bot1.fill.fore_color.rgb = C_WHITE
bot1.line.color.rgb = C_BLUE
bot1.line.width = Pt(1.5)
p_b1 = bot1.text_frame.paragraphs[0]
p_b1.text = "สรุปหัวใจสำคัญ: เราผสานจุดแข็งของ [P4] เนื้อเสียง AI + [P2, P5] โครงสร้างดนตรี + [P6] ชุดทดสอบผสม แล้วสร้าง Reliability Gate ของเราเองเพื่อคุม Low SD"
p_b1.font.name = FONT
p_b1.font.size = Pt(13)
p_b1.font.bold = True
p_b1.font.color.rgb = C_NAVY


# ==============================================================================
# SLIDE 2: SYSTEM BLUEPRINT — WHERE EACH PAPER [P1]–[P6] PLUGS INTO OUR ARCHITECTURE
# ==============================================================================
s2 = prs.slides.add_slide(blank_layout)
set_bg(s2)
add_clean_header(
    s2,
    "5 · ที่มาของแต่ละองค์ประกอบในระบบ",
    "แผนผังเชื่อมโยง: แต่ละส่วนของสถาปัตยกรรมเรามาจากเปเปอร์ไหน และส่วนไหนเราคิดค้นเพิ่ม",
    "2 / 2"
)


def add_box(slide, l, t, w, h, title, lines, border_c, bg_c=C_WHITE, title_c=C_NAVY):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(l), Inches(t), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = bg_c
    sh.line.color.rgb = border_c
    sh.line.width = Pt(2.0)

    tb = slide.shapes.add_textbox(Inches(l + 0.14), Inches(t + 0.10), Inches(w - 0.28), Inches(h - 0.16))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = FONT
    p0.font.size = Pt(14)
    p0.font.bold = True
    p0.font.color.rgb = title_c
    p0.space_after = Pt(4)

    for ln in lines:
        p = tf.add_paragraph()
        p.space_after = Pt(2.5)
        if isinstance(ln, tuple):
            k, v, col = ln
            r1 = p.add_run()
            r1.text = k + " "
            r1.font.name = FONT
            r1.font.size = Pt(12)
            r1.font.bold = True
            r1.font.color.rgb = col
            r2 = p.add_run()
            r2.text = v
            r2.font.name = FONT
            r2.font.size = Pt(12)
            r2.font.color.rgb = C_NAVY
        else:
            p.text = ln
            p.font.name = FONT
            p.font.size = Pt(12)
            p.font.color.rgb = C_NAVY


# 1. Input & Threat Protocol (Left)
add_box(
    s2, 0.65, 1.55, 2.75, 3.65,
    "ชุดข้อมูล & การโจมตีเสียง",
    [
        "• คลิปเสียงสั้น 5s / 10s",
        "• ปรับความดัง -14 LUFS",
        "• ทดสอบดัดแปลงผสม 3 แบบ (Unseen Chains A, B, C)",
        ("📌 ยืมข้อมูล FMA จาก:", "[P4] NMFP", C_PURPLE),
        ("📌 ยืมแนวคิดโจมตีผสมจาก:", "[P6] AudioMarkBench", C_RED),
    ],
    border_c=C_RED, bg_c=C_RED_BG, title_c=C_RED
)

# 2. Three Parallel Branches (Center-Left)
add_box(
    s2, 3.65, 1.55, 3.60, 1.12,
    "① แขนงเนื้อเสียง (Frozen NMFP)",
    [
        "• สกัด Spectrogram ➔ z_a (128 มิติ)",
        ("📌 หยิบมาจาก:", "[P4] NMFP (2025) แช่แข็งไว้", C_PURPLE),
    ],
    border_c=C_PURPLE, bg_c=C_PURPLE_BG, title_c=C_PURPLE
)

add_box(
    s2, 3.65, 2.82, 3.60, 1.18,
    "② แขนงโครงสร้างดนตรี (แก้ CG1)",
    [
        "• คอร์ด Chroma z_h (12) + จังหวะ Onset z_r (16)",
        ("📌 ต่อยอดจาก:", "[P2] Chromaprint + [P5] HashWave", C_BLUE),
    ],
    border_c=C_BLUE, bg_c=C_BLUE_BG, title_c=C_BLUE
)

add_box(
    s2, 3.65, 4.15, 3.60, 1.05,
    "③ แขนงวัดความสมบูรณ์สัญญาณ",
    [
        "• คำนวณ SNR + Spectral Entropy ➔ r_rel (2 มิติ)",
        ("★ สิ่งที่เราเพิ่มใหม่:", "ประเมินคุณภาพเสียงแบบไม่ต้องมีต้นฉบับ", C_GREEN),
    ],
    border_c=C_GREEN, bg_c=C_GREEN_BG, title_c=C_GREEN
)

# 3. Reliability-Gated Adapter (Center-Right)
add_box(
    s2, 7.50, 1.55, 2.85, 3.65,
    "★ Reliability-Gated\nAdapter (แก้ CG2 & CG3)",
    [
        ("★ สิ่งที่เราพัฒนาใหม่:", "เปลี่ยนจากน้ำหนักคงที่ของ [P5] HashWave เป็น Dynamic Gate", C_GREEN),
        "• คำนวณ w_a + w_h + w_r = 1 ด้วย Softmax รายคลิป",
        "• ลดผลกระทบแขนงที่พัง ➔ คุมค่า SD ให้ต่ำ (Low SD)",
        ("📌 วิธีฝึก:", "ยืม Triplet Loss จาก [P4] + เพิ่ม Modality Dropout 0.2", C_PURPLE),
    ],
    border_c=C_GREEN, bg_c=C_GREEN_BG, title_c=C_GREEN
)

# 4. FAISS & Evaluation (Right)
add_box(
    s2, 10.60, 1.55, 2.08, 3.65,
    "ค้นหาและเทียบผล",
    [
        "• ค้นในคลัง 10,000 เพลงด้วย FAISS (< 50 ms)",
        ("📌 แทนที่:", "DTW + Blockchain ที่ช้าของ [P5]", C_BLUE),
        ("📌 เทียบ Baselines:", "[P1] Dejavu\n[P2] Chromaprint\n[P3] PeakNetFP\n[P4] NMFP", C_SLATE),
    ],
    border_c=C_BLUE, bg_c=C_WHITE, title_c=C_BLUE
)

# Bottom Summary Table-like Banner
add_box(
    s2, 0.65, 5.42, 12.03, 1.40,
    "สรุปสั้นๆ เวลาพูดหน้าห้องสอบ (3 ประโยคจบ)",
    [
        ("1) แกนหลักเนื้อเสียงและวิธีฝึก:", "เราหยิบ Frozen CNN 128 มิติ, Triplet Loss และข้อมูล FMA มาจาก [P4] NMFP แล้วใช้ FAISS ค้นหาความเร็วสูงแทน DTW+Blockchain ของ [P5]", C_PURPLE),
        ("2) โครงสร้างดนตรีและชุดทดสอบ:", "เราหยิบแนวคิดคอร์ด 12 โน้ตจาก [P2] Chromaprint & [P5] HashWave มาเสริมจังหวะ Onset และยืมแนวคิดการโจมตีผสมจาก [P6] AudioMarkBench", C_BLUE),
        ("3) สิ่งที่เราสร้างใหม่ (Novelty):", "เราสร้างแขนงวัดคุณภาพเสียง (SNR + Entropy) และ Reliability-Gated Adapter เพื่อปรับน้ำหนักอัตโนมัติรายคลิป แก้ปัญหาผลแกว่ง (คุม Low SD)", C_GREEN),
    ],
    border_c=C_NAVY, bg_c=C_WHITE, title_c=C_NAVY
)

out_file = os.path.join("output", "Paper_Origins_2Slides.pptx")
os.makedirs("output", exist_ok=True)
prs.save(out_file)
print(f"Saved {out_file} ({os.path.getsize(out_file)} bytes)")

