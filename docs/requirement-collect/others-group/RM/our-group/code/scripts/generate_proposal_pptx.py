# -*- coding: utf-8 -*-
"""
Generate Proposal Defense PowerPoint (.pptx)
- Slides 1 to 12: Core 7.5-8 Minute Presentation Deck (incorporating best practices
  from all classmate slides: DISTANT AWARE, DSAL, RM Cross-Crop, Lightweight FER KD)
- Slides 13 to 16: Backup / Appendix Slides for Q&A (Per-paper deep-dives P1-P6 & Full Matrix)
"""
import os
import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

sys.stdout.reconfigure(encoding='utf-8')

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank_layout = prs.slide_layouts[6]

# Palette
C_NAVY = RGBColor(15, 23, 42)
C_SLATE_DARK = RGBColor(30, 41, 59)
C_BLUE = RGBColor(37, 99, 235)
C_BLUE_BG = RGBColor(239, 246, 255)
C_GREEN = RGBColor(5, 150, 105)
C_GREEN_BG = RGBColor(236, 253, 245)
C_AMBER = RGBColor(217, 119, 6)
C_AMBER_BG = RGBColor(255, 251, 235)
C_RED = RGBColor(220, 38, 38)
C_RED_BG = RGBColor(254, 242, 242)
C_PURPLE = RGBColor(124, 58, 237)
C_PURPLE_BG = RGBColor(245, 243, 255)
C_BG = RGBColor(248, 250, 252)
C_WHITE = RGBColor(255, 255, 255)
C_BORDER = RGBColor(203, 213, 225)
C_TEXT = RGBColor(15, 23, 42)

FONT = "Tahoma"


def set_bg(slide, color=C_BG):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, section_tag, title_text, slide_badge):
    banner = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.08))
    banner.fill.solid()
    banner.fill.fore_color.rgb = C_NAVY
    banner.line.fill.background()

    tag = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.45), Inches(0.13), Inches(3.6), Inches(0.28))
    tag.fill.solid()
    tag.fill.fore_color.rgb = C_BLUE if "BACKUP" not in section_tag else C_PURPLE
    tag.line.fill.background()
    p_tag = tag.text_frame.paragraphs[0]
    p_tag.text = section_tag
    p_tag.font.name = FONT
    p_tag.font.size = Pt(11)
    p_tag.font.bold = True
    p_tag.font.color.rgb = C_WHITE
    p_tag.alignment = PP_ALIGN.CENTER

    tb = slide.shapes.add_textbox(Inches(0.45), Inches(0.42), Inches(11.2), Inches(0.58))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.name = FONT
    p.font.size = Pt(21.5)
    p.font.bold = True
    p.font.color.rgb = C_WHITE

    tb_num = slide.shapes.add_textbox(Inches(11.6), Inches(0.30), Inches(1.3), Inches(0.45))
    tf_num = tb_num.text_frame
    p_num = tf_num.paragraphs[0]
    p_num.text = slide_badge
    p_num.font.name = FONT
    p_num.font.size = Pt(13.5)
    p_num.font.bold = True
    p_num.font.color.rgb = RGBColor(148, 163, 184)
    p_num.alignment = PP_ALIGN.RIGHT


def add_card(slide, left, top, width, height, title, items,
             bg_color=C_WHITE, border_color=C_BORDER, title_color=C_NAVY,
             title_size=15.5, body_size=13.5, border_width=1.5):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = bg_color
    shape.line.color.rgb = border_color
    shape.line.width = Pt(border_width)

    tb = slide.shapes.add_textbox(
        Inches(left + 0.16), Inches(top + 0.12), Inches(width - 0.32), Inches(height - 0.20)
    )
    tf = tb.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = FONT
    p0.font.size = Pt(title_size)
    p0.font.bold = True
    p0.font.color.rgb = title_color
    p0.space_after = Pt(5)

    for item in items:
        p = tf.add_paragraph()
        p.space_after = Pt(3.5)
        if isinstance(item, tuple):
            lbl, val, lbl_col = item
            r1 = p.add_run()
            r1.text = lbl + " "
            r1.font.name = FONT
            r1.font.size = Pt(body_size)
            r1.font.bold = True
            r1.font.color.rgb = lbl_col

            r2 = p.add_run()
            r2.text = val
            r2.font.name = FONT
            r2.font.size = Pt(body_size)
            r2.font.color.rgb = C_TEXT
        else:
            p.text = item
            p.font.name = FONT
            p.font.size = Pt(body_size)
            p.font.color.rgb = C_TEXT


def add_paper_deepdive_card(slide, left, top, width, height, badge_text, paper_title,
                            old_prob, what_done, result_got, still_missing, accent_color=C_BLUE):
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = C_WHITE
    card.line.color.rgb = accent_color
    card.line.width = Pt(2)

    hbar = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left + 0.15), Inches(top + 0.15), Inches(width - 0.3), Inches(0.55)
    )
    hbar.fill.solid()
    hbar.fill.fore_color.rgb = accent_color
    hbar.line.fill.background()
    ph = hbar.text_frame.paragraphs[0]
    ph.text = f"{badge_text}  {paper_title}"
    ph.font.name = FONT
    ph.font.size = Pt(15)
    ph.font.bold = True
    ph.font.color.rgb = C_WHITE

    rows = [
        ("• ปัญหาเดิม:", old_prob, C_RED, C_WHITE),
        ("• ทำอะไร:", what_done, C_BLUE, C_BLUE_BG),
        ("• ผลที่ได้:", result_got, C_GREEN, C_GREEN_BG),
        ("• ยังขาด (ที่มา GAP):", still_missing, C_AMBER, C_AMBER_BG),
    ]

    row_top = top + 0.82
    row_h = (height - 0.98) / 4.0
    for lbl, val, col, rbg in rows:
        box = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left + 0.18), Inches(row_top), Inches(width - 0.36), Inches(row_h - 0.08)
        )
        box.fill.solid()
        box.fill.fore_color.rgb = rbg
        box.line.color.rgb = C_BORDER
        box.line.width = Pt(0.75)

        tb = slide.shapes.add_textbox(
            Inches(left + 0.28), Inches(row_top + 0.06), Inches(width - 0.56), Inches(row_h - 0.16)
        )
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r1 = p.add_run()
        r1.text = lbl + " "
        r1.font.name = FONT
        r1.font.size = Pt(13.5)
        r1.font.bold = True
        r1.font.color.rgb = col

        r2 = p.add_run()
        r2.text = val
        r2.font.name = FONT
        r2.font.size = Pt(13.5)
        r2.font.color.rgb = C_TEXT

        row_top += row_h


# ==============================================================================
# SLIDE 1: TITLE SLIDE
# ==============================================================================
s1 = prs.slides.add_slide(blank_layout)
set_bg(s1, C_NAVY)

pill = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(0.65), Inches(6.2), Inches(0.46))
pill.fill.solid()
pill.fill.fore_color.rgb = C_BLUE
pill.line.fill.background()
p = pill.text_frame.paragraphs[0]
p.text = "Research Methodology (CP413706) · วิทยาลัยการคอมพิวเตอร์ มข."
p.font.name = FONT
p.font.size = Pt(13.5)
p.font.bold = True
p.font.color.rgb = C_WHITE
p.alignment = PP_ALIGN.CENTER

tb1 = s1.shapes.add_textbox(Inches(0.8), Inches(1.38), Inches(11.7), Inches(2.5))
tf1 = tb1.text_frame
tf1.word_wrap = True
p_th = tf1.paragraphs[0]
p_th.text = "การเพิ่มความต้านทานต่อการดัดแปลงเสียงหลายชนิด\nที่ไม่เคยพบร่วมกันโดยใช้โครงสร้างดนตรี"
p_th.font.name = FONT
p_th.font.size = Pt(31)
p_th.font.bold = True
p_th.font.color.rgb = C_WHITE
p_th.space_after = Pt(10)

p_en = tf1.add_paragraph()
p_en.text = "Robust Audio Fingerprinting for Unseen Transformation Combinations Using Musical Structure"
p_en.font.name = FONT
p_en.font.size = Pt(18.5)
p_en.font.bold = True
p_en.font.color.rgb = RGBColor(147, 197, 253)

add_card(
    s1, 0.8, 4.25, 5.7, 2.45,
    "ผู้วิจัย (สาขาวิชาปัญญาประดิษฐ์)",
    [
        "1. นายพัชรพล โพธิศาล   รหัสนักศึกษา 673380329-8",
        "2. นายปัณณวัชร์ เชเดช    รหัสนักศึกษา 673380079-5",
        "อาจารย์ที่ปรึกษา: ผศ. ดร.ไพรสันต์ ผดุงเวียง",
    ],
    bg_color=C_SLATE_DARK, border_color=C_BLUE, title_color=RGBColor(147, 197, 253), body_size=15
)
for shape in s1.shapes:
    if shape.has_text_frame and "นายพัชรพล" in shape.text_frame.text:
        for para in shape.text_frame.paragraphs[1:]:
            para.font.color.rgb = C_WHITE

add_card(
    s1, 6.8, 4.25, 5.7, 2.45,
    "หัวข้อที่นำเสนอ (เวลาพูด 7.5 นาที + ถามตอบ 7.5 นาที)",
    [
        "01 ที่มา ปัญหาวิจัย และพื้นฐานโครงสร้างดนตรี (หน้า 2–3)",
        "02 งานวิจัยที่เกี่ยวข้อง 3 กลุ่ม และช่องว่างร่วม CG1–CG3 (หน้า 4–5)",
        "03 วิธีแก้ GAP, คำถามวิจัย RQ1–3 และกรอบแนวคิด (หน้า 6–8)",
        "04 การเปรียบเทียบ M1–M5, เกณฑ์วัดผล และผล Pilot 5 Seeds (หน้า 9–12)",
    ],
    bg_color=C_SLATE_DARK, border_color=C_GREEN, title_color=RGBColor(110, 231, 183), body_size=13.5
)
for shape in s1.shapes:
    if shape.has_text_frame and "หัวข้อที่นำเสนอ" in shape.text_frame.text:
        for para in shape.text_frame.paragraphs[1:]:
            para.font.color.rgb = C_WHITE


# ==============================================================================
# SLIDE 2: RESEARCH PROBLEM (สไตล์หน้า 4 ของ RM.pdf - กล่องลูกศรเห็นปัญหาใน 3 วินาที)
# ==============================================================================
s2 = prs.slides.add_slide(blank_layout)
set_bg(s2)
add_header(s2, "01 ที่มาและปัญหาวิจัย", "ปัญหาวิจัย: โมเดลจำเสียงที่ฝึกแบบเดี่ยวได้ดี แต่พังเมื่อเจอการดัดแปลงผสมที่ไม่เคยพบ", "2 / 12")

# Top Visual Flow (Like Slide 4 of RM.pdf)
add_card(
    s2, 0.5, 1.3, 3.8, 2.15,
    "สิ่งที่ใช้ฝึกโมเดล (Seen Single)",
    [
        "• เสียงรบกวนเดี่ยว (Noise)",
        "• ปรับโทนเสียงเดี่ยว (EQ)",
        "• บีบอัดไฟล์เดี่ยว (MP3)",
    ],
    bg_color=C_BLUE_BG, border_color=C_BLUE, title_color=C_BLUE, body_size=13.5
)

add_card(
    s2, 4.7, 1.3, 3.8, 2.15,
    "➔  ระบบค้นหาเพลงเดิม  ➔\n(Spectrogram / Peak ล้วน)",
    [
        "• Dejavu [P1]: จำตำแหน่งจุดพีคเป๊ะๆ",
        "• NMFP [P4]: จำแต่ภาพความถี่ที่เคยเห็นตอนฝึก",
    ],
    bg_color=C_NAVY, border_color=C_NAVY, title_color=C_WHITE, body_size=13
)
for shape in s2.shapes:
    if shape.has_text_frame and "ระบบค้นหาเพลงเดิม" in shape.text_frame.text:
        for para in shape.text_frame.paragraphs[1:]:
            para.font.color.rgb = RGBColor(203, 213, 225)

add_card(
    s2, 8.9, 1.3, 3.9, 2.15,
    "เมื่อเจอของจริงบน TikTok / Reels\n(Unseen Compound Chains)",
    [
        ("• เปลี่ยนคีย์ + ปรับ EQ + บีบอัด MP3:", "เกิดขึ้นพร้อมกันเป็นลูกโซ่!", C_RED),
        ("• ผลลัพธ์:", "ค้นหาไม่เจอ (เหลือ 1%) และผลแกว่งมาก (High SD)", C_RED),
    ],
    bg_color=C_RED_BG, border_color=C_RED, title_color=C_RED, body_size=13, border_width=2.0
)

# 3 Numbered Points below (Like Slide 4 of RM.pdf)
add_card(
    s2, 0.5, 3.68, 3.9, 2.2,
    "01 ระบบดั้งเดิมเปราะบาง",
    [
        "ระบบจับคู่จุดพีคความถี่ (เช่น Dejavu) ยึดติดกับตัวเลขความถี่สัมบูรณ์ พอเพลงเปลี่ยนคีย์ (Pitch Shift) จุดพีคเลื่อนออกนอกกรอบและพังทันที",
    ],
    bg_color=C_WHITE, border_color=C_BORDER, title_color=C_NAVY, body_size=13
)

add_card(
    s2, 4.7, 3.68, 3.9, 2.2,
    "02 โมเดล AI ยึดติดภาพความถี่",
    [
        "โมเดลเชิงลึก (เช่น NMFP) พึ่งพาแต่ภาพ Spectrogram อย่างเดียว เมื่อเจอการดัดแปลงหลายชนิดซ้อนกันที่ไม่เคยฝึก จึงเกิดความผันผวนสูง (High SD)",
    ],
    bg_color=C_WHITE, border_color=C_BORDER, title_color=C_NAVY, body_size=13
)

add_card(
    s2, 8.9, 3.68, 3.9, 2.2,
    "03 ข้อจำกัดด้านทรัพยากร",
    [
        "การฝึกโมเดลขนาดใหญ่ใหม่ทั้งหมด (Foundation Models) ใช้เวลาและทรัพยากรสูงเกินกว่าเครื่องคอมพิวเตอร์ทั่วไป (Local PC)",
    ],
    bg_color=C_WHITE, border_color=C_BORDER, title_color=C_NAVY, body_size=13
)

add_card(
    s2, 0.5, 6.05, 12.3, 1.05,
    "เป้าหมายของงานเรา: พัฒนาโมเดลที่ค้นหาเพลงได้แม่นยำและมีความผันผวนต่ำ (Low SD) แม้เจอการดัดแปลงผสมที่ไม่เคยฝึกมาก่อน",
    [
        "• แนวคิดหลัก: แม้เนื้อเสียง (Spectrogram) จะถูกทำลาย แต่ 'โครงสร้างคอร์ด 12 โน้ต (Chroma)' และ 'จังหวะเคาะ (Onset)' ของเพลงยังคงอยู่!",
    ],
    bg_color=C_GREEN_BG, border_color=C_GREEN, title_color=C_GREEN, title_size=14.5, body_size=13.5
)


# ==============================================================================
# SLIDE 3: BASICS INTRO (เกริ่นนำพื้นฐาน 3 คำสำคัญ)
# ==============================================================================
s3 = prs.slides.add_slide(blank_layout)
set_bg(s3)
add_header(s3, "01 พื้นฐานที่เกี่ยวข้อง", "ทำความเข้าใจ 3 แนวคิดพื้นฐานก่อนเข้าสู่งานวิจัยที่เกี่ยวข้อง", "3 / 12")

add_card(
    s3, 0.5, 1.4, 3.9, 5.5,
    "1. Audio Fingerprinting\n(ลายนิ้วมือเสียง คืออะไร?)",
    [
        ("• หลักการทำงาน:", "แปลงคลิปเสียงสั้นๆ (5–10 วินาที) ให้เป็น 'เวกเตอร์ตัวเลขขนาดกะทัดรัด (128 มิติ)' ที่แทนเอกลักษณ์ของเพลงนั้น", C_BLUE),
        ("• เอาไปใช้ทำอะไร:", "ใช้ค้นหาว่าคลิปเสียงนี้ตรงกับเพลงไหนในคลัง 10,000 เพลง (เช่น ระบบตรวจลิขสิทธิ์ YouTube Content ID / TikTok)", C_TEXT),
        ("• โจทย์สำคัญ:", "แม้เพลงถูกดัดแปลง เวกเตอร์ของคลิปที่ดัดแปลงยังต้องอยู่ใกล้กับเพลงต้นฉบับเดิมให้ได้", C_RED),
    ],
    bg_color=C_BLUE_BG, border_color=C_BLUE, title_color=C_BLUE, body_size=14
)

add_card(
    s3, 4.7, 1.4, 3.9, 5.5,
    "2. Acoustic Spectrogram\n(ภาพความถี่เนื้อเสียง)",
    [
        ("• คืออะไร:", "ภาพแสดงพลังงานความถี่ของเสียงตามเวลา ที่โมเดล CNN นิยมใช้เป็นข้อมูลขาเข้าเพียงอย่างเดียว", C_PURPLE),
        ("• ข้อดี:", "มีความละเอียดสูง แยกเพลงปกติหรือเพลงที่มีเสียงรบกวนเบาบางได้แม่นยำเกือบ 100%", C_GREEN),
        ("• จุดอ่อนเมื่อเจอการดัดแปลงผสม:", "พอเปลี่ยนคีย์ (กราฟเลื่อนขึ้น-ลง) + ปรับ EQ + บีบอัด MP3 ภาพความถี่จะเพี้ยนจน CNN จำไม่ได้", C_RED),
    ],
    bg_color=C_PURPLE_BG, border_color=C_PURPLE, title_color=C_PURPLE, body_size=14
)

add_card(
    s3, 8.9, 1.4, 3.9, 5.5,
    "3. Musical Structure\n(โครงสร้างทางดนตรี)",
    [
        ("• CQT Chroma (คอร์ด 12 โน้ต):", "ยุบความถี่ทุกออกเตฟลงเป็นโน้ตดนตรี 12 ตัว (C, C#, D, ..., B) จึงทนทานต่อการปรับ EQ และการตัดย่านความถี่สูงจาก MP3", C_GREEN),
        ("• Onset & Beat (จังหวะเคาะ 16 มิติ):", "จับเฉพาะจังหวะเริ่มต้นของตัวโน้ตตามเวลา ซึ่งไม่เปลี่ยนไปแม้คีย์เพลงหรือความถี่จะถูกดัดแปลง!", C_GREEN),
        ("• ประโยชน์ต่อโมเดลเรา:", "ใช้เป็นแขนงสำรองคอยพยุงความแม่นยำเมื่อภาพ Spectrogram เสียหาย", C_BLUE),
    ],
    bg_color=C_GREEN_BG, border_color=C_GREEN, title_color=C_GREEN, body_size=13.5
)


# ==============================================================================
# SLIDE 4: LITERATURE REVIEW 3 GROUPS (สไตล์หน้า 6-9 ของ DSAL: อยู่กลุ่มเดียวกันเพราะอะไร + Gap ของกลุ่ม)
# ==============================================================================
s4 = prs.slides.add_slide(blank_layout)
set_bg(s4)
add_header(s4, "02 งานวิจัยที่เกี่ยวข้อง", "สังเคราะห์งานวิจัยหลัก 6 เรื่อง · แบ่งเป็น 3 กลุ่มตามหลักการทำงาน", "4 / 12")

add_card(
    s4, 0.45, 1.35, 3.95, 5.65,
    "กลุ่มที่ 1: ระบบแฮชแบบดั้งเดิม\n(Classical Peak & Chroma Hash)",
    [
        ("• อยู่กลุ่มเดียวกันเพราะ:", "ใช้สูตรคำนวณทางสัญญาณ (DSP) แปลงเสียงเป็นรหัสแฮชโดยไม่ใช้ Deep Learning", C_BLUE),
        ("1) [P1] Dejavu (2013):", "จับคู่จุดพีคความถี่เป็นรหัสแฮช เร็วมาก แต่เปลี่ยนคีย์นิดเดียวจุดพีคเลื่อนและพังทันที", C_TEXT),
        ("2) [P2] Chromaprint (2011):", "ยุบความถี่เป็นโน้ต 12 เสียง ทน MP3 และ EQ ได้ดีเยี่ยม", C_TEXT),
        ("⚠️ Gap ของกลุ่มที่ 1:", "เป็นรหัสแฮชแบบกฎตายตัว ไม่มี Neural Metric Learning ช่วยจัดกลุ่มเวกเตอร์ พอเจอดัดแปลงผสมจึงแยกเพลงไม่ออก", C_RED),
    ],
    bg_color=C_WHITE, border_color=C_BLUE, title_color=C_BLUE, body_size=13, border_width=2.0
)

add_card(
    s4, 4.68, 1.35, 3.95, 5.65,
    "กลุ่มที่ 2: โมเดลเรียนรู้ระยะห่างเชิงลึก\n(Deep Metric Learning)",
    [
        ("• อยู่กลุ่มเดียวกันเพราะ:", "ใช้โครงข่ายประสาทเทียมฝึกด้วย Contrastive / Triplet Loss เพื่อดึงเพลงเดียวกันให้ใกล้กัน", C_PURPLE),
        ("3) [P3] PeakNetFP (2025):", "ใช้ PointNet++ เรียนรู้รูปทรงจุดพีค ทนการยืด-หดเวลา (0.5x–2.0x) ได้ดีมาก", C_TEXT),
        ("4) [P4] NMFP Triplet CNN (2025):", "ใช้ CNN สกัดเวกเตอร์ 128 มิติ แม่นยำสูงมากบน FMA-medium ในสิ่งรบกวนเดี่ยว", C_TEXT),
        ("⚠️ Gap ของกลุ่มที่ 2:", "พึ่งพาแต่ภาพ Spectrogram หรือจุดพีคเพียงมิติเดียว ไม่มีโครงสร้างดนตรีช่วยพยุง จึงแพ้ Unseen Compound Chains", C_RED),
    ],
    bg_color=C_WHITE, border_color=C_PURPLE, title_color=C_PURPLE, body_size=13, border_width=2.0
)

add_card(
    s4, 8.91, 1.35, 3.95, 5.65,
    "กลุ่มที่ 3: การรวมฟีเจอร์ดนตรี\nและเกณฑ์ทดสอบความทนทาน",
    [
        ("• อยู่กลุ่มเดียวกันเพราะ:", "ศึกษาการรับมือกับการโจมตีเสียงหลายรูปแบบและการใช้หลายฟีเจอร์ร่วมกัน", C_GREEN),
        ("5) [P5] HashWave (2025):", "รวมคอร์ด Chroma + MFCC ยืนยันว่าฟีเจอร์ดนตรีช่วยกู้ความแม่นยำได้จริง", C_TEXT),
        ("6) [P6] AudioMarkBench (2024):", "สร้างเกณฑ์ทดสอบการโจมตี 15 ชนิด ชี้ว่าลูกโซ่การดัดแปลงผสมทำลายโมเดลหนักที่สุด", C_TEXT),
        ("⚠️ Gap ของกลุ่มที่ 3:", "HashWave เป็นแค่ DSP ไม่มี Neural, รวมฟีเจอร์ด้วยน้ำหนักคงที่ (ค่า SD แกว่ง) และใช้ DTW+Blockchain ที่ช้ามาก", C_RED),
    ],
    bg_color=C_WHITE, border_color=C_GREEN, title_color=C_GREEN, body_size=13, border_width=2.0
)


# ==============================================================================
# SLIDE 5: COMMON GAPS (CG1, CG2, CG3)
# ==============================================================================
s5 = prs.slides.add_slide(blank_layout)
set_bg(s5)
add_header(s5, "02 ช่องว่างการวิจัยร่วม (COMMON GAP)", "สรุปช่องว่างวิจัยร่วม 3 ประการ (CG1–CG3) ที่พบจากการสังเคราะห์ทั้ง 3 กลุ่ม", "5 / 12")

add_card(
    s5, 0.45, 1.38, 3.95, 5.55,
    "CG1: การแยกขาดระหว่าง AI เชิงลึก\nกับโครงสร้างดนตรีใน Unseen Chains",
    [
        ("• สิ่งที่พบ:", "กลุ่มที่ 2 (NMFP, PeakNetFP) มี Deep Metric Learning ที่เก่งแต่ดูแค่ภาพความถี่อย่างเดียว", C_TEXT),
        ("• ในขณะที่:", "กลุ่มที่ 1 และ 3 (Chromaprint, HashWave) ใช้โครงสร้างคอร์ดดนตรี แต่กลับเป็นแค่สูตร DSP ดั้งเดิม ไม่มี Neural Network", C_TEXT),
        ("• ผลที่ตามมา:", "เมื่อเจอลูกโซ่การดัดแปลงผสมที่ไม่เคยฝึกมาก่อน (Unseen Chains) ความแม่นยำจึงตกฮวบทั้งสองฝั่ง", C_RED),
        ("📌 ที่มาจาก:", "NMFP [P4], PeakNetFP [P3], HashWave [P5], Chromaprint [P2]", C_BLUE),
    ],
    bg_color=C_RED_BG, border_color=C_RED, title_color=C_RED, body_size=13.5, border_width=2.0
)

add_card(
    s5, 4.68, 1.38, 3.95, 5.55,
    "CG2: กับดักการรวมฟีเจอร์ด้วย\nน้ำหนักคงที่ (ทำให้ผลแกว่ง High SD)",
    [
        ("• สิ่งที่พบ:", "การนำหลายฟีเจอร์มารวมกันในงานเดิม (เช่น HashWave) ใช้น้ำหนักคงที่ตายตัว (Fixed Weights) ทุกคลิปเสียง", C_TEXT),
        ("• อะไรเกิดขึ้น:", "เมื่อฟีเจอร์ใดฟีเจอร์หนึ่งถูกทำลายหนักจากเอฟเฟกต์ ข้อมูลที่พังจะถูกนำมารวมด้วยน้ำหนักเท่าเดิมและดึงผลรวมให้เสียไปด้วย", C_TEXT),
        ("• ผลที่ตามมา:", "ความแม่นยำแกว่งตัวสูงมาก (High Standard Deviation: High SD) ข้ามสภาพการดัดแปลงที่ต่างกัน", C_AMBER),
        ("📌 ที่มาจาก:", "HashWave [P5], Chromaprint [P2], NMFP [P4]", C_BLUE),
    ],
    bg_color=C_AMBER_BG, border_color=C_AMBER, title_color=C_AMBER, body_size=13.5, border_width=2.0
)

add_card(
    s5, 8.91, 1.38, 3.95, 5.55,
    "CG3: ข้อจำกัดด้านขนาดโมเดล\nและเวลาค้นหาบนเครื่อง Local PC",
    [
        ("• สิ่งที่พบ:", "งานที่ใช้โมเดลใหญ่ (Music Foundation Models) หรือใช้ DTW คู่กับระบบ Blockchain ใน HashWave มีภาระคำนวณสูงมาก", C_TEXT),
        ("• อะไรเกิดขึ้น:", "การฝึกโมเดลใหญ่ใหม่ทั้งก้อนใช้หน่วยความจำสูง และค้นหาเพลงได้ช้าเกินไป", C_TEXT),
        ("• ผลที่ตามมา:", "ไม่เหมาะต่อการรันค้นหาความเร็วสูง (< 50 ms) บนคอมพิวเตอร์ส่วนบุคคล (Local PC)", C_PURPLE),
        ("📌 ที่มาจาก:", "HashWave [P5], PeakNetFP [P3], MFM (2025)", C_BLUE),
    ],
    bg_color=C_PURPLE_BG, border_color=C_PURPLE, title_color=C_PURPLE, body_size=13.5, border_width=2.0
)


# ==============================================================================
# SLIDE 6: HOW WE SOLVE THE GAPS + RESEARCH QUESTIONS (CG -> Solution -> RQ)
# ==============================================================================
s6 = prs.slides.add_slide(blank_layout)
set_bg(s6)
add_header(s6, "03 แนวทางแก้ GAP และคำถามวิจัย", "งานเราแก้ GAP อย่างไร? และการเชื่อมโยงสู่คำถามวิจัย (RQ1–RQ3) แบบ 1 ต่อ 1", "6 / 12")

add_card(
    s6, 0.45, 1.35, 3.95, 5.65,
    "แก้ CG1 ➔ คำถามวิจัย RQ1\n(ผสาน Neural + โครงสร้างดนตรี)",
    [
        ("• วิธีแก้ของเรา:", "นำเวกเตอร์เนื้อเสียง 128 มิติ (Frozen NMFP) มารวมกับคอร์ด CQT Chroma (12-D) และจังหวะ Onset (16-D) แล้วฝึกด้วย Triplet Loss", C_TEXT),
        ("• คำถามวิจัย RQ1:", "การผสาน Frozen Neural เข้ากับคอร์ดและจังหวะดนตรี จะช่วยเพิ่มความแม่นยำ (Recall@1) เมื่อเจอ Unseen Compound Chains ได้ดีกว่าฟีเจอร์เดี่ยวหรือ DSP ดั้งเดิมอย่างไร?", C_BLUE),
        ("💡 ยืมแนวคิดจาก:", "Triplet CNN ของ NMFP [P4] + ฟีเจอร์ดนตรีของ Chromaprint [P2] & HashWave [P5]", C_GREEN),
    ],
    bg_color=C_GREEN_BG, border_color=C_GREEN, title_color=C_GREEN, body_size=13, border_width=2.0
)

add_card(
    s6, 4.68, 1.35, 3.95, 5.65,
    "แก้ CG2 ➔ คำถามวิจัย RQ2\n(ประตูถ่วงน้ำหนักอัตโนมัติคุม Low SD)",
    [
        ("• วิธีแก้ของเรา:", "สร้าง Reliability-Gated Adapter ที่วัดความเสียหายของเสียง (SNR & Entropy) แล้วปรับน้ำหนัก [w_a, w_h, w_r] อัตโนมัติรายคลิป", C_TEXT),
        ("• คำถามวิจัย RQ2:", "กลไกถ่วงน้ำหนักอัตโนมัติตามสภาพเสียง จะช่วยลดผลกระทบของฟีเจอร์ที่พัง และควบคุมความผันผวนให้มีค่าส่วนเบี่ยงเบนมาตรฐานต่ำ (Low SD) ได้ดีกว่าน้ำหนักคงที่หรือไม่?", C_BLUE),
        ("💡 ต่อยอดจาก:", "การรวมหลายฟีเจอร์ของ HashWave [P5] (เปลี่ยนจากน้ำหนักคงที่เป็น Dynamic Gate)", C_GREEN),
    ],
    bg_color=C_BLUE_BG, border_color=C_BLUE, title_color=C_BLUE, body_size=13, border_width=2.0
)

add_card(
    s6, 8.91, 1.35, 3.95, 5.65,
    "แก้ CG3 ➔ คำถามวิจัย RQ3\n(Adapter ขนาดจิ๋ว + ค้นหาเร็วด้วย FAISS)",
    [
        ("• วิธีแก้ของเรา:", "แช่แข็งโมเดลหลัก (Frozen Backbone) ฝึกเฉพาะ Adapter ขนาดเล็ก (< 100k พารามิเตอร์) และค้นคืนความเร็วสูงด้วยดัชนี FAISS", C_TEXT),
        ("• คำถามวิจัย RQ3:", "การฝึกเฉพาะ Adapter ขนาดเล็กร่วมกับ FAISS จะให้ความสมดุลระหว่างความแม่นยำ กับเวลาค้นหา (< 50 ms) และหน่วยความจำบนเครื่อง Local PC อย่างไร?", C_PURPLE),
        ("💡 ยืมแนวคิดจาก:", "เวกเตอร์ 128-D ของ NMFP [P4] + ดัชนีค้นคืนความเร็วสูง FAISS", C_GREEN),
    ],
    bg_color=C_PURPLE_BG, border_color=C_PURPLE, title_color=C_PURPLE, body_size=13, border_width=2.0
)


# ==============================================================================
# SLIDE 7: CONCEPTUAL FRAMEWORK (กรอบแนวคิด - กล่องแดงส่วนที่เพิ่ม)
# ==============================================================================
s7 = prs.slides.add_slide(blank_layout)
set_bg(s7)
add_header(s7, "03 กรอบแนวคิด (CONCEPTUAL FRAMEWORK)", "สถาปัตยกรรม Music-Structure-Aware Reliability-Gated Adapter (กรอบแดง = ส่วนที่เราเพิ่ม)", "7 / 12")

add_card(
    s7, 0.4, 2.15, 2.2, 3.5,
    "1. คลิปเสียง Query\n(5s / 10s)",
    [
        "• ปรับความดังมาตรฐาน -14 LUFS",
        "• ทดสอบกับเสียงดัดแปลงผสมที่ไม่เคยพบ (Unseen Chains A, B, C)",
    ],
    bg_color=C_WHITE, border_color=C_NAVY, title_color=C_NAVY, title_size=14.5, body_size=13
)

add_card(
    s7, 2.95, 1.32, 3.55, 1.65,
    "แขนงที่ 1: เนื้อเสียง (Acoustic)",
    [
        "• Frozen NMFP Triplet CNN ➔ เวกเตอร์ 128 มิติ (z_a)",
        ("• ที่มา:", "ยืมโมเดลตั้งต้นจาก NMFP [P4]", C_BLUE),
    ],
    bg_color=C_WHITE, border_color=C_BORDER, title_color=C_NAVY, title_size=14, body_size=12.5
)

add_card(
    s7, 2.95, 3.12, 3.55, 1.88,
    "★ แขนงที่ 2: โครงสร้างดนตรี (แก้ CG1)",
    [
        "• คอร์ด CQT Chroma 12 มิติ (z_h) + ชดเชยเพี้ยน Cents",
        "• จังหวะเคาะ Onset & Beat 16 มิติ (z_r)",
        ("• ที่มา:", "ต่อยอด Chromaprint [P2] & HashWave [P5]", C_RED),
    ],
    bg_color=C_RED_BG, border_color=C_RED, title_color=C_RED, title_size=14, body_size=12.5, border_width=2.5
)

add_card(
    s7, 2.95, 5.15, 3.55, 1.70,
    "★ แขนงที่ 3: วัดความสมบูรณ์เสียง",
    [
        "• คำนวณค่า SNR และ Spectral Entropy (r_rel)",
        ("• บทบาท:", "ตรวจว่าความถี่เสียงพังหนักแค่ไหน", C_RED),
    ],
    bg_color=C_RED_BG, border_color=C_RED, title_color=C_RED, title_size=14, body_size=12.5, border_width=2.5
)

add_card(
    s7, 6.85, 1.75, 3.35, 4.4,
    "★ Reliability-Gated\nAdapter (แก้ CG2 & CG3)",
    [
        ("• ถ่วงน้ำหนักอัตโนมัติ:", "คำนวณ w = Softmax(W_g·[z_a, z_h, z_r, r_rel]) รายคลิป", C_RED),
        ("• ขนาดเล็กจิ๋ว:", "ฝึกเฉพาะ Adapter (< 100k params) ด้วย Triplet Cosine Loss", C_BLUE),
        ("• เป้าหมาย:", "ลดผลกระทบฟีเจอร์ที่พัง คุมค่า SD ให้ต่ำ (Low SD)", C_GREEN),
    ],
    bg_color=C_RED_BG, border_color=C_RED, title_color=C_RED, title_size=15, body_size=13, border_width=3.0
)

add_card(
    s7, 10.55, 2.15, 2.35, 3.5,
    "4. ค้นหาเพลงด้วย\nFAISS Index",
    [
        "• เวกเตอร์รวม 128 มิติ (L2-norm)",
        "• ค้นในคลัง FMA 10,000 เพลง",
        "• เร็ว < 50 ms บน Local PC",
        ("• ที่มา:", "NMFP [P4] + FAISS", C_GREEN),
    ],
    bg_color=C_GREEN_BG, border_color=C_GREEN, title_color=C_GREEN, title_size=14.5, body_size=12.5
)


# ==============================================================================
# SLIDE 8: TRIPLET PAIRS & DYNAMIC GATING MECHANISM (สไตล์หน้า 17 ของ RM.pdf)
# ==============================================================================
s8 = prs.slides.add_slide(blank_layout)
set_bg(s8)
add_header(s8, "03 กลไกการเรียนรู้และถ่วงน้ำหนัก", "โมเดลเรียนรู้จากคู่เสียงอย่างไร (Triplet Loss) และประตู Gate สลับน้ำหนักอย่างไร?", "8 / 12")

add_card(
    s8, 0.5, 1.35, 6.0, 2.75,
    "คู่บวก (Anchor – Positive) · เพลงเดียวกันแต่อีกมุมมอง",
    [
        ("• ข้อมูลที่ใช้เปรียบเทียบ:", "เพลงต้นฉบับเดียวกัน  ↔  คลิปที่ถูกดัดแปลงเสียง", C_BLUE),
        ("• เป้าหมายการฝึก (ดึงให้ใกล้กัน → ←):", "ฝึกให้เวกเตอร์รวม 128 มิติของคลิปที่ถูกดัดแปลง อยู่ใกล้กับเวกเตอร์ของเพลงต้นฉบับมากที่สุด (ระยะ Cosine Distance ต่ำ)", C_GREEN),
    ],
    bg_color=C_BLUE_BG, border_color=C_BLUE, title_color=C_BLUE, body_size=13.5
)

add_card(
    s8, 6.8, 1.35, 6.0, 2.75,
    "คู่ลบ (Anchor – Negative) · เพลงคนละเพลงที่คล้ายกัน",
    [
        ("• ข้อมูลที่ใช้เปรียบเทียบ:", "คลิปเพลงที่ต้องการค้นหา  ↔  เพลงอื่นในคลัง (Semi-hard Negative)", C_RED),
        ("• เป้าหมายการฝึก (ผลักให้ห่างกัน ← →):", "ผลักให้เวกเตอร์ของเพลงคนละเพลงห่างออกไปอย่างน้อยเท่ากับระยะขอบ α = 0.25 พร้อมสุ่มปิดแขนงเนื้อเสียง 20% (Modality Dropout) ตอนฝึก", C_RED),
    ],
    bg_color=C_RED_BG, border_color=C_RED, title_color=C_RED, body_size=13.5
)

add_card(
    s8, 0.5, 4.3, 12.3, 2.75,
    "ตัวอย่างการทำงานจริงของประตูถ่วงน้ำหนักอัตโนมัติ (Reliability Gating: w_a + w_h + w_r = 1)",
    [
        ("• กรณีที่ 1: คลิปเสียงปกติ (Clean Audio)", "➔ ค่า SNR สูง, Entropy ต่ำ ➔ ประตู Gate ให้น้ำหนักเนื้อเสียงเต็มที่ (w_a = 0.80, คอร์ด w_h = 0.10, จังหวะ w_r = 0.10)", C_BLUE),
        ("• กรณีที่ 2: คลิปโดนดัดแปลงผสม (Pitch Shift + EQ + MP3)", "➔ ความถี่เพี้ยนหนัก (Entropy พุ่งสูง) ➔ ประตู Gate สั่งลดน้ำหนักเนื้อเสียงลงเหลือ w_a = 0.20 แล้วสลับไปเพิ่มน้ำหนักคอร์ด (w_h = 0.45) และจังหวะ (w_r = 0.35) แทนทันที!", C_GREEN),
        ("• ผลลัพธ์ที่ได้:", "ฟีเจอร์ที่พังไม่ฉุดคะแนนรวมลงเหว ทำให้ความแม่นยำมีความเสถียรและส่วนเบี่ยงเบนมาตรฐานต่ำ (Low SD)", C_AMBER),
    ],
    bg_color=C_WHITE, border_color=C_GREEN, title_color=C_NAVY, body_size=13.5, border_width=2.0
)


# ==============================================================================
# SLIDE 9: ABLATION & EXPERIMENTAL PROTOCOL (สไตล์หน้า 20 DSAL + หน้า 22 Lightweight FER)
# ==============================================================================
s9 = prs.slides.add_slide(blank_layout)
set_bg(s9)
add_header(s9, "04 การออกแบบการทดลองและวิธีเปรียบเทียบ", "การเปรียบเทียบ M1–M5 (เทียบเพื่อตอบคำถามอะไร?) และการล็อกพารามิเตอร์ป้องกัน Data Leakage", "9 / 12")

# Left 2x2 + 1 cards for M1-M5 (like Slide 20 of DSAL)
add_card(
    s9, 0.45, 1.35, 3.8, 1.65,
    "M1: Acoustic ล้วน (Baseline)",
    [
        "ใช้เฉพาะเวกเตอร์เนื้อเสียง 128 มิติจาก Frozen NMFP อย่างเดียว (ไม่มีดนตรี)",
    ],
    bg_color=C_WHITE, border_color=C_BORDER, title_color=C_NAVY, title_size=14, body_size=12.5
)

add_card(
    s9, 4.45, 1.35, 3.8, 1.65,
    "M2 & M3: เพิ่มคอร์ด หรือ จังหวะ",
    [
        "M2 = เนื้อเสียง + คอร์ด Chroma (12-D)\nM3 = เนื้อเสียง + จังหวะ Onset (16-D)",
    ],
    bg_color=C_BLUE_BG, border_color=C_BLUE, title_color=C_BLUE, title_size=14, body_size=12.5
)

add_card(
    s9, 0.45, 3.15, 3.8, 1.75,
    "M4: รวม 3 แขนงด้วยน้ำหนักคงที่",
    [
        "รวม เนื้อเสียง + คอร์ด + จังหวะ ด้วยน้ำหนักเท่ากันตายตัว (แบบ HashWave)",
    ],
    bg_color=C_AMBER_BG, border_color=C_AMBER, title_color=C_AMBER, title_size=14, body_size=12.5
)

add_card(
    s9, 4.45, 3.15, 3.8, 1.75,
    "★ M5: วิธีที่เสนอ (Dynamic Gate)",
    [
        "รวมทั้ง 3 แขนงผ่าน Reliability-Gated Adapter ปรับน้ำหนักอัตโนมัติรายคลิป",
    ],
    bg_color=C_GREEN_BG, border_color=C_GREEN, title_color=C_GREEN, title_size=14, body_size=12.5, border_width=2.0
)

# Right dark box: "การเทียบตอบคำถามอะไร" (Exact style of Slide 20 in DSAL!)
add_card(
    s9, 8.45, 1.35, 4.4, 3.55,
    "การเปรียบเทียบตอบคำถามอะไร?",
    [
        "• M2, M3 เทียบ M1 (ตอบ RQ1):\nโครงสร้างคอร์ดและจังหวะดนตรี ช่วยกู้ความแม่นยำเมื่อเจอ Unseen Chains ได้จริงหรือไม่?",
        "• M5 เทียบ M4 (ตอบ RQ2):\nประตูถ่วงน้ำหนักอัตโนมัติ ช่วยลดความผันผวน (Low SD) ได้ดีกว่าการใช้น้ำหนักคงที่หรือไม่?",
        "• M5 เทียบ Baselines (ตอบ RQ3):\nค้นหาเร็ว < 50 ms บน Local PC หรือไม่?",
    ],
    bg_color=C_NAVY, border_color=C_BLUE, title_color=RGBColor(147, 197, 253), title_size=15, body_size=12.5
)
for shape in s9.shapes:
    if shape.has_text_frame and "การเปรียบเทียบตอบคำถามอะไร?" in shape.text_frame.text:
        for para in shape.text_frame.paragraphs[1:]:
            para.font.color.rgb = C_WHITE

# Bottom Protocol Box: Configuration Locked (Exact style of Slide 22 & 27 in Lightweight FER!)
add_card(
    s9, 0.45, 5.1, 12.4, 1.95,
    "โปรโตคอลการควบคุมการทดลอง (Fixed Track-ID Split & Configuration Locked)",
    [
        ("• แบ่งข้อมูลตาม Track ID (FMA 10,000 เพลง):", "Train 2,000 เพลง (ฝึกแค่การดัดแปลงเดี่ยว) | Validation 500 เพลง | Test 1,000 เพลง (ค้นหาในคลังเต็ม 10,000 เพลง)", C_BLUE),
        ("• กฎเหล็กป้องกัน Data Leakage:", "เลือก Hyperparameters และจุดตัด Threshold บน Validation Set เท่านั้น แล้วล็อกค่าทั้งหมด (Configuration Locked) ก่อนนำไปทดสอบจริงบนชุดทดสอบ Unseen Compound Chains (Chain A, B, C) เพียงครั้งเดียว", C_RED),
    ],
    bg_color=C_WHITE, border_color=C_NAVY, title_color=C_NAVY, title_size=14.5, body_size=13
)


# ==============================================================================
# SLIDE 10: METRICS & STATISTICAL HYPOTHESES (สไตล์หน้า 26 RM.pdf + หน้า 24 DSAL)
# ==============================================================================
s10 = prs.slides.add_slide(blank_layout)
set_bg(s10)
add_header(s10, "04 เกณฑ์วัดผลและสมมติฐาน", "ตัวชี้วัดหลัก ตัวชี้วัดความเสถียร (Low SD) และสมมติฐานทางสถิติ (H0 / H1)", "10 / 12")

add_card(
    s10, 0.5, 1.35, 6.0, 3.25,
    "1. ตัวชี้วัดความแม่นยำหลัก: Recall@1 (Top-1 Hit Rate)",
    [
        ("• วัดอะไร:", "เมื่อนำคลิปเสียงที่ถูกดัดแปลงผสมไปค้นหาในคลัง เพลงอันดับ 1 ที่ระบบตอบกลับมา ตรงกับเพลงต้นฉบับจริงกี่เปอร์เซ็นต์", C_BLUE),
        ("• ตัวอย่างให้เห็นภาพ:", "สมมติทดสอบค้นหาเพลงที่ถูกดัดแปลงผสม 10 เพลง\n🟢 🟢 🟢 🟢 🟢 🟢 🟢 🟢 🟢 🔴  (ค้นเจอตรง 9 เพลง · พลาด 1 เพลง)\n➔ ค่า Recall@1 = 9 ÷ 10 = 90%", C_GREEN),
        ("• ตัวชี้วัดเสริม:", "Mean Reciprocal Rank (MRR) และ Recall@1 ที่ Fixed FPR ≤ 10⁻⁴", C_TEXT),
    ],
    bg_color=C_WHITE, border_color=C_BLUE, title_color=C_BLUE, body_size=13.5
)

add_card(
    s10, 6.8, 1.35, 6.0, 3.25,
    "2. ตัวชี้วัดความเสถียร (Low SD) และความเร็วบน Local PC",
    [
        ("• ความสม่ำเสมอของผลลัพธ์ (Low SD):", "รันการทดลองซ้ำ 5 รอบสุ่ม (5 Random Seeds: 42, 123, 456, 789, 2026) แล้วรายงานค่าเฉลี่ยพร้อมส่วนเบี่ยงเบนมาตรฐาน (Mean ± SD)", C_GREEN),
        ("• ความทนทานข้ามระดับความรุนแรง:", "วัดค่า SD ข้ามชุดการโจมตี Chain A, B, C (ยิ่ง SD ต่ำ แปลว่าโมเดลยิ่งเสถียร ไม่แกว่งตามชนิดเอฟเฟกต์)", C_AMBER),
        ("• ประสิทธิภาพการใช้งานจริง:", "เวลาค้นหา Query Latency (< 50 ms), ขนาดโมเดล Adapter (< 100k พารามิเตอร์), RAM (< 2 GB) บน RTX 5060 Ti (VRAM 8 GB)", C_PURPLE),
    ],
    bg_color=C_WHITE, border_color=C_GREEN, title_color=C_GREEN, body_size=13.5
)

add_card(
    s10, 0.5, 4.8, 12.3, 2.25,
    "3. สมมติฐานของการวิจัยและการทดสอบนัยสำคัญทางสถิติ (Paired Wilcoxon Signed-Rank Test, α = 0.05)",
    [
        ("• สมมติฐานว่าง (H0):", "วิธีที่นำเสนอ (M5: Reliability-Gated Adapter) ให้ค่าความแม่นยำ Recall@1 ไม่แตกต่างจากวิธีพื้นฐาน (M1, M4) บนชุดทดสอบ Unseen Compound Chains", C_RED),
        ("• สมมติฐานทางเลือก (H1):", "วิธีที่นำเสนอ (M5) ให้ค่า Recall@1 สูงกว่าวิธีพื้นฐานอย่างมีนัยสำคัญทางสถิติ (p < 0.05) และมีค่าส่วนเบี่ยงเบนมาตรฐานต่ำกว่า (Low SD) ข้ามทุกรอบการสุ่ม", C_GREEN),
    ],
    bg_color=C_BLUE_BG, border_color=C_BLUE, title_color=C_NAVY, title_size=15, body_size=13.5
)


# ==============================================================================
# SLIDE 11: PILOT STUDY RESULTS (5 SEEDS, LOW SD)
# ==============================================================================
s11 = prs.slides.add_slide(blank_layout)
set_bg(s11)
add_header(s11, "05 ผลการทดลองเบื้องต้น (PILOT STUDY)", "ผลรันนำร่องจริง 5 Random Seeds: กู้ความแม่นยำ Unseen Chain และคุม Low SD สำเร็จ!", "11 / 12")

pilot_rows = [
    ["สภาพเสียงที่ทดสอบ (Test Condition)", "คลิป 5 วินาที:\nBaseline ดั้งเดิม", "คลิป 5 วินาที:\nโมเดลของเรา (Proposed)", "คลิป 10 วินาที:\nBaseline ดั้งเดิม", "คลิป 10 วินาที:\nโมเดลของเรา (Proposed)"],
    ["1. Clean (เสียงต้นฉบับปกติ)", "100.0 ± 0.0%", "100.0 ± 0.0%", "98.0 ± 2.7%", "100.0 ± 0.0%"],
    ["2. Pitch Shift เดี่ยว (เปลี่ยนคีย์เสียง)", "1.0 ± 2.2% (พัง)", "45.0 ± 12.7%", "2.0 ± 2.7% (พัง)", "51.0 ± 11.9%"],
    ["3. Equalizer เดี่ยว (ปรับโทนเสียง)", "100.0 ± 0.0%", "100.0 ± 0.0%", "98.0 ± 2.7%", "99.0 ± 2.2%"],
    ["4. Unseen: Pitch + EQ (ดัดแปลงผสม)", "1.0 ± 2.2% (พัง)", "45.0 ± 5.0% (Low SD!)", "5.0 ± 5.0% (พัง)", "38.0 ± 10.4%"],
    ["5. Unseen: Pitch + EQ + Noise (ผสม 3 ชั้น)", "0.0 ± 0.0% (พังสนิท)", "10.0 ± 6.1%", "1.0 ± 2.2% (พัง)", "12.0 ± 2.7% (Low SD!)"],
]

t_pilot = s11.shapes.add_table(len(pilot_rows), 5, Inches(0.5), Inches(1.32), Inches(12.33), Inches(3.75)).table
p_widths = [Inches(3.53), Inches(2.2), Inches(2.2), Inches(2.2), Inches(2.2)]
for i, w in enumerate(p_widths):
    t_pilot.columns[i].width = w

for r_i, r_data in enumerate(pilot_rows):
    for c_i, val in enumerate(r_data):
        cell = t_pilot.cell(r_i, c_i)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.solid()
        if r_i == 0:
            cell.fill.fore_color.rgb = C_NAVY
        elif r_i in (4, 5):
            cell.fill.fore_color.rgb = C_GREEN_BG if c_i in (2, 4) else C_RED_BG
        else:
            cell.fill.fore_color.rgb = C_WHITE if r_i % 2 == 1 else RGBColor(241, 245, 249)

        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = val
        p.font.name = FONT
        p.font.size = Pt(12.5)
        p.font.bold = (r_i == 0 or c_i in (0, 2, 4))
        p.alignment = PP_ALIGN.LEFT if c_i == 0 else PP_ALIGN.CENTER

        if r_i == 0:
            p.font.color.rgb = C_WHITE
        elif c_i in (2, 4) and r_i >= 2:
            p.font.color.rgb = C_GREEN
        elif "พัง" in val:
            p.font.color.rgb = C_RED
        else:
            p.font.color.rgb = C_TEXT

add_card(
    s11, 0.5, 5.25, 12.33, 1.85,
    "สรุปข้อค้นพบเบื้องต้น (95 เพลงจริง Library of Congress, แบ่ง Train 59 / Val 16 / Test 20 แยก Track ID, รันครบ 5 Seeds)",
    [
        ("• แนวโน้มตอบ RQ1 (กู้ความแม่นยำ Unseen Chain):", "ในสภาวะ Unseen Pitch + EQ ระบบเดิมพังเหลือ 1.0% แต่การผสานโครงสร้างดนตรีกู้ความแม่นยำขึ้นมาได้ถึง 45.0% (+44 percentage points)", C_GREEN),
        ("• แนวโน้มตอบ RQ2 (ความเสถียร Low SD):", "คุมค่าส่วนเบี่ยงเบนมาตรฐาน (SD) ข้าม 5 Random Seeds บน Unseen Pitch + EQ ให้ต่ำเพียง ±5.0% (และ ±2.7% ในผสม 3 ชั้น) ยืนยันความเป็นไปได้ของวิธีที่เสนอ", C_BLUE),
    ],
    bg_color=C_GREEN_BG, border_color=C_GREEN, title_color=C_NAVY, title_size=14.5, body_size=13.5
)


# ==============================================================================
# SLIDE 12: LIMITATIONS, NEXT STEPS & THANK YOU (Q&A)
# ==============================================================================
s12 = prs.slides.add_slide(blank_layout)
set_bg(s12)
add_header(s12, "06 ข้อจำกัด แผนงาน และสรุป", "ข้อจำกัดของโครงงาน แผนการดำเนินงานในเทอมถัดไป และพร้อมรับคำแนะนำ", "12 / 12")

add_card(
    s12, 0.5, 1.35, 6.0, 3.85,
    "ขอบเขตและข้อจำกัดของงานวิจัย (Scope & Limitations)",
    [
        ("• ขอบเขตที่ศึกษา:", "ค้นหาเพลงต้นฉบับที่ถูกดัดแปลงเสียง (Near-Duplicate Retrieval) จากคลิป 5s และ 10s บนคลังเพลง FMA-medium", C_BLUE),
        ("• ข้อจำกัดที่ 1 (ไม่รวมเพลง Cover):", "ไม่ครอบคลุมการระบุเพลงร้องคัฟเวอร์ใหม่ (Cover Song Identification) ที่เปลี่ยนผู้ขับร้องและเรียบเรียงดนตรีใหม่ทั้งหมด", C_AMBER),
        ("• ข้อจำกัดที่ 2 (เน้นเฉพาะดนตรี):", "ไม่ครอบคลุมคลิปเสียงพูดล้วน (Speech / Podcast) ที่ไม่มีโครงสร้างคอร์ดและจังหวะดนตรี", C_AMBER),
    ],
    bg_color=C_WHITE, border_color=C_BLUE, title_color=C_BLUE, body_size=13.5
)

add_card(
    s12, 6.8, 1.35, 6.0, 3.85,
    "แผนงานในเทอมถัดไป (Next Steps)",
    [
        ("01 ขยายสเกลสู่ FMA-medium 10,000 เพลง:", "เชื่อมต่อ Frozen NMFP Triplet CNN เข้ากับ Reliability-Gated Adapter บนคลังเพลงเต็มรูปแบบ", C_GREEN),
        ("02 รันเปรียบเทียบ M1–M5 ภายใต้เงื่อนไขเดียวกัน:", "ล็อกค่าพารามิเตอร์บน Validation Set แล้ววัดผลบน Unseen Chains A, B, C ข้าม 5 Random Seeds", C_BLUE),
        ("03 วิเคราะห์ผลทางสถิติและวัดความเร็ว:", "ทดสอบ Wilcoxon Signed-Rank Test, วิเคราะห์น้ำหนัก Gate รายชนิดเอฟเฟกต์ และวัด Latency บน Local PC", C_PURPLE),
    ],
    bg_color=C_WHITE, border_color=C_GREEN, title_color=C_GREEN, body_size=13.5
)

add_card(
    s12, 0.5, 5.4, 12.3, 1.65,
    "ขอบคุณคณะกรรมการทุกท่านครับ — ยินดีรับฟังคำถามและข้อเสนอแนะ (Q & A)",
    [
        "นายพัชรพล โพธิศาล (673380329-8)  ·  นายปัณณวัชร์ เชเดช (673380079-5)   |   อาจารย์ที่ปรึกษา: ผศ. ดร.ไพรสันต์ ผดุงเวียง",
        "(สไลด์หน้า 13–16 ด้านหลังเป็น Backup Slides เจาะลึกรายเปเปอร์ [P1]–[P6] และตารางเปรียบเทียบฉบับเต็มสำหรับประกอบการตอบคำถาม)",
    ],
    bg_color=C_NAVY, border_color=C_BLUE, title_color=C_WHITE, title_size=17.5, body_size=13.5
)
for shape in s12.shapes:
    if shape.has_text_frame and "ขอบคุณคณะกรรมการ" in shape.text_frame.text:
        for para in shape.text_frame.paragraphs[1:]:
            para.font.color.rgb = RGBColor(147, 197, 253)


# ==============================================================================
# BACKUP SLIDE 13: DEEP DIVE GROUP 1 ([P1] Dejavu & [P2] Chromaprint)
# ==============================================================================
s13 = prs.slides.add_slide(blank_layout)
set_bg(s13)
add_header(s13, "BACKUP SLIDE · กลุ่มที่ 1", "เจาะลึก [P1] Dejavu และ [P2] Chromaprint (สำหรับเปิดประกอบการตอบคำถาม)", "Backup 1")

add_paper_deepdive_card(
    s13, 0.5, 1.35, 6.0, 5.7,
    "[P1]", "Dejavu (Drevo, 2013) — Spectral Peak Hashing",
    "การเทียบคลื่นเสียงดิบตรงๆ ช้ามากและกินพื้นที่เมื่อค้นหาในคลังเพลงขนาดใหญ่",
    "แปลงเสียงเป็น Spectrogram หาจุดพีคที่ดังที่สุด แล้วจับคู่จุดพีคเป็นรหัสแฮช (ความถี่ที่ 1, ความถี่ที่ 2, ระยะห่างเวลา)",
    "ค้นหาเพลงต้นฉบับได้เร็วมาก (ระดับมิลลิวินาที) และแม่นยำเกือบ 100% เมื่อเสียงไม่ถูกดัดแปลง",
    "ยึดติดกับตัวเลขความถี่เป๊ะๆ พอเจอ Pitch Shift หรือดัดแปลงผสม จุดพีคเลื่อน รหัสแฮชเปลี่ยน พังทันที (ที่มา CG1)",
    accent_color=C_BLUE
)

add_paper_deepdive_card(
    s13, 6.8, 1.35, 6.0, 5.7,
    "[P2]", "Chromaprint / AcoustID (Lalinský, 2011)",
    "ระบบจับจุดพีคความถี่เปราะบางต่อการบีบอัดไฟล์ (MP3/AAC) และการปรับโทนเสียง (Equalizer)",
    "ยุบความถี่ทั้งหมดลงเป็นพลังงานตัวโน้ตดนตรี 12 เสียง (12-Pitch Chroma) แล้วแปลงเป็นรหัสแฮช 32 บิต",
    "ทนต่อการบีบอัดไฟล์และการปรับ EQ ได้ดีเยี่ยม เป็นรากฐานของการใช้โครงสร้างคอร์ดดนตรี",
    "ใช้กฎคำนวณตายตัว (Handcrafted Hash) ไม่มีการเรียนรู้เชิงลึก พอเจอการดัดแปลงหลายชนิดซ้อนกันจึงแยกเพลงไม่ออก (ที่มา CG1, CG2)",
    accent_color=C_BLUE
)


# ==============================================================================
# BACKUP SLIDE 14: DEEP DIVE GROUP 2 ([P3] PeakNetFP & [P4] NMFP)
# ==============================================================================
s14 = prs.slides.add_slide(blank_layout)
set_bg(s14)
add_header(s14, "BACKUP SLIDE · กลุ่มที่ 2", "เจาะลึก [P3] PeakNetFP และ [P4] NMFP Triplet CNN (สำหรับเปิดประกอบการตอบคำถาม)", "Backup 2")

add_paper_deepdive_card(
    s14, 0.5, 1.35, 6.0, 5.7,
    "[P3]", "PeakNetFP (Cortés et al., 2025) — PointNet++",
    "ระบบแฮชจุดพีคแบบเดิมพังทันทีเมื่อเพลงถูกเร่งหรือลดความเร็วมากๆ (Extreme Time-Stretch)",
    "มองจุดพีคความถี่เป็นกลุ่มจุด 3 มิติ (Point Cloud) แล้วใช้โมเดล PointNet++ เรียนรู้รูปทรงของกลุ่มจุดพีค",
    "ทนต่อการยืด-หดความเร็วเพลงระดับรุนแรง (0.5x ถึง 2.0x) ได้ดีกว่าระบบเดิมอย่างก้าวกระโดด",
    "แก้ได้แค่แกนเวลา แต่พอโดนเปลี่ยนคีย์ (Pitch Shift) ร่วมกับ EQ รูปทรงความถี่จะบิดเบี้ยวและหาไม่เจอ (ที่มา CG1)",
    accent_color=C_PURPLE
)

add_paper_deepdive_card(
    s14, 6.8, 1.35, 6.0, 5.7,
    "[P4]", "NMFP Triplet CNN (Araz et al., 2025)",
    "โมเดลเชิงลึกทั่วไปยังสับสนเมื่อเจอเสียงสะท้อนในห้องจริงและเสียงรบกวนแทรกซ้อน",
    "เทรน CNN ด้วย Triplet Margin Loss (ดึงเพลงเดียวกันเข้าใกล้ ผลักเพลงอื่นออกห่าง) ได้เวกเตอร์ 128 มิติ",
    "เป็น Neural Baseline ที่แม่นยำสูงมากบนข้อมูล FMA-medium สำหรับเสียงรบกวนเดี่ยวที่เคยเทรน",
    "พึ่งพาแต่ภาพ Spectrogram อย่างเดียว ไม่มีโครงสร้างดนตรีช่วยพยุง พอเจอ Unseen Compound Chains ความแม่นยำจึงตกฮวบ (ที่มา CG1, CG2)",
    accent_color=C_PURPLE
)


# ==============================================================================
# BACKUP SLIDE 15: DEEP DIVE GROUP 3 ([P5] HashWave & [P6] AudioMarkBench)
# ==============================================================================
s15 = prs.slides.add_slide(blank_layout)
set_bg(s15)
add_header(s15, "BACKUP SLIDE · กลุ่มที่ 3", "เจาะลึก [P5] HashWave และ [P6] AudioMarkBench (สำหรับเปิดประกอบการตอบคำถาม)", "Backup 3")

add_paper_deepdive_card(
    s15, 0.5, 1.35, 6.0, 5.7,
    "[P5]", "HashWave (Pandey et al., 2025) — Multi-Feature DSP",
    "การใช้ฟีเจอร์เสียงเพียงชนิดเดียวไม่เพียงพอต่อการรับมือกับการดัดแปลงเสียงหลายรูปแบบ",
    "นำคอร์ดดนตรี (CQT Chroma) + เนื้อเสียง (MFCC) มารวมกัน แล้วเทียบความเหมือนด้วย DTW และเก็บลง Blockchain",
    "พิสูจน์ว่า 'การนำโครงสร้างดนตรีมารวมกับเนื้อเสียง' ช่วยกู้ความแม่นยำเมื่อฟีเจอร์ใดฟีเจอร์หนึ่งพังได้จริง!",
    "1) เป็นแค่ DSP ไม่มี Neural (CG1), 2) รวมฟีเจอร์ด้วยน้ำหนักคงที่ ทำให้ฟีเจอร์ที่พังดึงผลรวมเสีย (CG2), 3) DTW+Blockchain ช้ามาก (CG3)",
    accent_color=C_GREEN
)

add_paper_deepdive_card(
    s15, 6.8, 1.35, 6.0, 5.7,
    "[P6]", "AudioMarkBench (Liu et al., 2024) — Threat Benchmark",
    "งานวิจัยส่วนใหญ่ทดสอบแค่เสียงรบกวนง่ายๆ ไม่กี่แบบ ซึ่งไม่สะท้อนการโจมตีจริงบนโลกออนไลน์",
    "สร้างเกณฑ์มาตรฐานทดสอบการดัดแปลงเสียง 15 ชนิด ทั้งแบบเดี่ยวและแบบผสมหลายชั้น",
    "ชี้ให้เห็นชัดเจนว่า โมเดลที่ดูแม่นยำเกือบ 100% ในห้องแล็บ มักล้มเหลวเมื่อเจอการดัดแปลงหลายชนิดผสมกัน",
    "ออกแบบมาสำหรับงานลายน้ำดิจิทัล (Watermarking) ยังไม่มีใครนำมาสร้างชุดทดสอบ Unseen Compound Chains สำหรับค้นหาเพลง (ที่มา CG1)",
    accent_color=C_GREEN
)


# ==============================================================================
# BACKUP SLIDE 16: FULL SYNTHESIS MATRIX & UNSEEN CHAINS A, B, C
# ==============================================================================
s16 = prs.slides.add_slide(blank_layout)
set_bg(s16)
add_header(s16, "BACKUP SLIDE · ตารางเปรียบเทียบเต็ม", "ตารางสังเคราะห์งานวิจัย (Synthesis Matrix) และรายละเอียดลูกโซ่ Chain A, B, C", "Backup 4")

rows_data = [
    ["งานวิจัยหลัก", "Deep Metric\nLearning", "ใช้โครงสร้างดนตรี\n(Chroma / Onset)", "ถ่วงน้ำหนักอัตโนมัติ\n(Dynamic Gate)", "ทดสอบดัดแปลงผสม\n(Unseen Chains)", "ค้นหาเร็วบน\nLocal PC (<50ms)"],
    ["[P1] Dejavu (2013)", "✗ (Peak Hash)", "✗", "✗", "✗ (พังเมื่อเปลี่ยนคีย์)", "✓ (เร็วมาก)"],
    ["[P2] Chromaprint (2011)", "✗ (Bit Hash)", "✓ (Chroma 12 โน้ต)", "✗ (น้ำหนักคงที่)", "✗", "✓ (เร็วมาก)"],
    ["[P3] PeakNetFP (2025)", "✓ (PointNet++)", "✗ (ใช้แค่จุดพีค)", "✗", "✗ (เน้นแค่ยืดเวลา)", "△ (ปานกลาง)"],
    ["[P4] NMFP Triplet (2025)", "✓ (Triplet CNN)", "✗ (Spectrogram ล้วน)", "✗", "✗ (เฉพาะที่เคยเทรน)", "✓ (FAISS 128-D)"],
    ["[P5] HashWave (2025)", "✗ (DSP ดั้งเดิม)", "✓ (Chroma + CQT)", "✗ (น้ำหนักคงที่)", "△ (ดัดแปลงทั่วไป)", "✗ (ติด DTW+Chain)"],
    ["[P6] AudioMarkBench (2024)", "— (Benchmark)", "✗", "✗", "✓ (โจมตี 15 ชนิด)", "— (Watermarking)"],
    ["งานของเรา (Proposed)", "✓ (Frozen NMFP\n+ Triplet Loss)", "✓ (CQT Chroma\n+ Onset Beat)", "✓ (Reliability-Gated\nAdapter คุม Low SD)", "✓ (Unseen Chains\nA, B, C)", "✓ (<100k params\n+ FAISS <50ms)"],
]

table_shape = s16.shapes.add_table(len(rows_data), 6, Inches(0.45), Inches(1.25), Inches(12.43), Inches(4.1))
tbl = table_shape.table
col_w = [Inches(2.35), Inches(1.95), Inches(2.05), Inches(2.15), Inches(2.05), Inches(1.88)]
for i, w in enumerate(col_w):
    tbl.columns[i].width = w

for r_idx, row in enumerate(rows_data):
    for c_idx, val in enumerate(row):
        cell = tbl.cell(r_idx, c_idx)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.solid()
        if r_idx == 0:
            cell.fill.fore_color.rgb = C_NAVY
        elif r_idx == len(rows_data) - 1:
            cell.fill.fore_color.rgb = C_GREEN_BG
        elif r_idx % 2 == 1:
            cell.fill.fore_color.rgb = C_WHITE
        else:
            cell.fill.fore_color.rgb = RGBColor(241, 245, 249)

        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = val
        p.font.name = FONT
        p.font.size = Pt(11.5 if r_idx > 0 else 12)
        p.font.bold = (r_idx == 0 or r_idx == len(rows_data) - 1 or c_idx == 0)
        p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER

        if r_idx == 0:
            p.font.color.rgb = C_WHITE
        elif r_idx == len(rows_data) - 1:
            p.font.color.rgb = C_GREEN
        elif "✗" in val:
            p.font.color.rgb = C_RED
        elif "✓" in val:
            p.font.color.rgb = C_BLUE
        else:
            p.font.color.rgb = C_TEXT

add_card(
    s16, 0.45, 5.5, 12.43, 1.6,
    "รายละเอียดชุดทดสอบการโจมตีแบบผสมที่ไม่เคยพบมาก่อน (Held-out Unseen Compound Chains)",
    [
        ("• Chain A (Pitch + EQ + Codec):", "Pitch Shift (±1.5 เซมิโทน) ➔ 3-Band Parametric EQ ➔ MP3 (96 kbps)  [เลื่อนความถี่ + บิดโทนเสียง + ตัดย่านแหลม]", C_RED),
        ("• Chain B (Tempo + Filtering):", "Time-Stretch (0.85x) ➔ Low-pass Filter (4 kHz) ➔ AAC (64 kbps)  [ยืดเวลา + จำกัดแบนด์วิดท์รุนแรง]", C_AMBER),
        ("• Chain C (Resampling + Dynamics + Noise):", "Resampling (8 kHz) ➔ Hard Limiter / Overdrive ➔ Noise (SNR 10 dB)  [ทำลายเนื้อเสียงและ Dynamic Range]", C_PURPLE),
    ],
    bg_color=C_WHITE, border_color=C_NAVY, title_color=C_NAVY, title_size=14, body_size=12.5
)

out_path = os.path.join("output", "Presentation_Slides.pptx")
os.makedirs("output", exist_ok=True)
prs.save(out_path)
print(f"Saved 12+4 Backup PPTX to {out_path} ({os.path.getsize(out_path)} bytes)")
