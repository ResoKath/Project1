# 📌 Current State: Research Methodology (RM) Project
> **เอกสารสถานะปัจจุบันของโครงการวิจัย (Last Updated: 2026-10-02)**

---

## 1. ข้อมูลพื้นฐานโครงการ (Project Overview)

* **รายวิชา**: Research Methodology (RM) — สาขาวิทยาการคอมพิวเตอร์และปัญญาประดิษฐ์ (CS-AI), มหาวิทยาลัยขอนแก่น (KKU)
* **อาจารย์ที่ปรึกษา (Advisor)**: อาจารย์ ปริศาน์ ผดุงเวียง (Aj. Prisan Padungweang)
* **ชื่อหัวข้อวิจัย (ภาษาไทย)**: 
  *การเพิ่มความทนทานของระบบลายนิ้วมือเสียงต่อชุดการดัดแปลงที่ไม่เคยพบร่วมกัน โดยใช้โครงสร้างดนตรี*
* **Research Title (English)**: 
  *Robust Audio Fingerprinting for Unseen Transformation Combinations Using Musical Structure*
* **ชื่อหัวข้อสำรอง (Alternative Title)**:
  *Improving Audio Fingerprint Robustness with DSP Normalization and Lightweight Feature Fusion*
* **ข้อกำหนดสำคัญจากอาจารย์ที่ปรึกษา (Advisor Guidance)**:
  > *"Robust topic MUST have low SD"* — งานวิจัยที่เน้นความทนทาน (Robustness) จะต้องควบคุมค่าส่วนเบี่ยงเบนมาตรฐาน (Standard Deviation: SD) ข้ามระดับความรุนแรงของการดัดแปลงให้ต่ำ เพื่อพิสูจน์ความเสถียรของระบบอย่างมีนัยสำคัญทางสถิติ
* **สภาพแวดล้อมฮาร์ดแวร์เป้าหมาย (Target Environment)**:
  Local PC (AMD Ryzen 7 9800X3D / NVIDIA GeForce RTX 5060 Ti 8GB VRAM / 32GB RAM) โดยเน้นสถาปัตยกรรมที่ไม่ต้องเทรนโมเดลขนาดใหญ่ใหม่ทั้งหมด (Frozen Backbone + Lightweight Adapter)

---

## 2. ที่มา ปัญหา และช่องว่างงานวิจัย (Research Problem & Gap)

1. **ปัญหาของระบบ Audio Fingerprinting (AFP) ปัจจุบัน**:
   - ระบบแบบดั้งเดิม (Classical DSP เช่น Dejavu, Chromaprint) และระบบ Neural Metric Learning ยุคใหม่ (เช่น NMFP 2025, PeakNetFP 2025) มีความแม่นยำสูงเมื่อเผชิญกับสิ่งรบกวนเดี่ยวๆ (Single Transformations เช่น Noise, Reverb) หรือการดัดแปลงที่เห็นมาก่อนในชุดฝึก (Seen Augmentations)
2. **ช่องว่างในโลกความเป็นจริง (Real-World Research Gap)**:
   - เสียงบนแพลตฟอร์ม Social Media / Streaming (เช่น TikTok, YouTube Shorts, Reels) มักถูกดัดแปลงแบบผสมข้ามหมวดหมู่ต่อเนื่องกัน (Compound / Unseen Cross-Category Transformations) เช่น **Pitch Shift + Parametric EQ + Codec Compression** หรือ **Dynamic Time-Stretching + Low-pass Filtering** เพื่อดัดแปลงสไตล์ (Nightcore/Daycore) หรือหลบเลี่ยงระบบตรวจจับลิขสิทธิ์ (Content ID Evasion)
   - โมเดลปัจจุบันส่วนใหญ่มีประสิทธิภาพตกลงอย่างรุนแรง (High False Negative / Low Recall) เมื่อเจอชุดดัดแปลงผสมที่ไม่เคยพบมาก่อน
3. **ข้อจำกัดด้านทรัพยากร (Resource Constraints)**:
   - การเทรนโมเดลขนาดใหญ่แบบ Full End-to-End ต้องใช้พลังประมวลผลสูงเกินกว่าจะนำไปใช้งานทั่วไปได้ ดังนั้นการออกแบบจึงมุ่งเน้น **การสกัดคุณลักษณะโครงสร้างดนตรี (Harmonic & Rhythmic Cues) มาผสานเข้ากับ Neural Fingerprint ผ่านกลไกถ่วงน้ำหนักความน่าเชื่อถือ (Reliability-Gated Adapter)**

---

## 3. คำถามและวัตถุประสงค์การวิจัย (RQs & Objectives)

### คำถามการวิจัย (Research Questions)
* **RQ1**: ประสิทธิภาพการระบุเพลง (Recall@1 / HR@1) ของระบบ Audio Fingerprinting ปัจจุบันลดลงมากน้อยเพียงใด เมื่อเปลี่ยนจากการทดสอบด้วย Clean/Single Transformations ไปเป็น Unseen Cross-category Transformation Combinations?
* **RQ2**: การผสาน Frozen Neural Audio Fingerprint เข้ากับคุณลักษณะโครงสร้างทางดนตรี (Harmonic Chroma และ Rhythmic Onset/Beat) ผ่าน **Music-Structure-Aware Reliability-Gated Adapter** ช่วยเพิ่ม Recall@1 (ที่ Fixed FPR $\le 10^{-4}$) และลดค่าความผันผวน (SD) ภายใต้ Unseen Combinations ได้ดีกว่า Strong Baselines หรือไม่?
* **RQ3**: ระบบที่เสนอมีอัตราแลกเปลี่ยน (Trade-off) ระหว่างความแม่นยำ/ความเสถียร กับประสิทธิภาพการประมวลผล (Query Latency, Peak RAM, Checkpoint Size) บนเครื่อง Local PC อย่างไร?

### วัตถุประสงค์การวิจัย (Objectives: O1 – O4)
1. **O1**: สำรวจและวัดส่วนต่างของประสิทธิภาพ (Performance Gap) ระหว่าง Single และ Compound Unseen Transformations
2. **O2**: ออกแบบและพัฒนาสถาปัตยกรรม **Music-Structure-Aware Reliability-Gated Adapter**
3. **O3**: ประเมินเปรียบเทียบ Retrieval Accuracy และความเสถียร (Low SD) เทียบกับ SOTA Baselines
4. **O4**: วิเคราะห์ขีดความสามารถการทำงานจริง (Latency, RAM, Storage) บนเครื่องคอมพิวเตอร์ส่วนบุคคล

---

## 4. กรอบระเบียบวิธีวิจัยและสถาปัตยกรรมระบบ (Methodology & Architecture)

### 4.1 สถาปัตยกรรมระบบ (Proposed Architecture)
```
[Query Audio (5s / 10s)]
       │
       ├───► [Branch 1: Neural Acoustic] ──► Frozen NMFP Encoder (8kHz) ──► Acoustic Vector (128-D)
       │
       ├───► [Branch 2: Musical Structure]
       │         ├── Librosa CQT Chroma Extractor ──────────────────────► Harmonic Vector (12-D)
       │         └── Onset Strength / Beat Envelope ───────────────────► Rhythmic Vector (16-D)
       │
       └───► [Branch 3: Reliability Estimator] ──► SNR & Spectral Peak Entropy
                                                            │
                                                            ▼
                              [Music-Structure-Aware Reliability-Gated Adapter]
                                    (Dynamic Weighting & Vector Fusion)
                                                            │
                                                            ▼
                                              [FAISS Cosine Similarity Index]
                                                            │
                                                            ▼
                                        [Identified Track ID + Confidence Score]
```

### 4.2 ชุดการโจมตีแบบผสม (Transformation Attack Chains)
* **Chain A (Pitch + Spectral + Codec)**:  
  Pitch Shift ($\pm 1.5$ st) $\rightarrow$ 3-Band Parametric EQ $\rightarrow$ MP3 Compression (96 kbps)
* **Chain B (Tempo + Bandwidth)**:  
  Non-uniform Time-Stretch ($0.85\times$) $\rightarrow$ High-cut Bandwidth (4 kHz) $\rightarrow$ AAC (64 kbps)
* **Chain C (Resampling + Dynamics + Noise)**:  
  Resampling (8 kHz) $\rightarrow$ Limiter / Overdrive $\rightarrow$ Real-world Background Noise (SNR 10 dB)

### 4.3 โมเดลเปรียบเทียบ (Baselines)
1. **Classical DSP**: Dejavu (Spectral Peak Combinatorial Hashes), Chromaprint (AcoustID)
2. **Sparse Neural DSP**: PeakNetFP (2025)
3. **Deep Metric Learning**: NMFP (2025 - Frozen Triplet CNN Backbone)
4. **Fixed Fusion**: Concatenation ด้วยค่าน้ำหนักคงที่ (Fixed-Weight Fusion)

### 4.4 ข้อมูลและตัวชี้วัด (Dataset & Metrics)
* **ชุดข้อมูล**: Free Music Archive (FMA-medium) 10,000 แทร็ก
  * *Train Set*: 2,000 แทร็ก (ฝึกเฉพาะ Adapter ด้วย Single Augmentations)
  * *Validation Set*: 500 แทร็ก
  * *Test Set*: 1,000 แทร็ก (ทดสอบเฉพาะ Unseen Chains A, B, C)
* **ตัวชี้วัดหลัก**:
  * Top-1 Hit Rate (HR@1) / Recall@1 ที่ Fixed False-Positive Rate ($FPR \le 10^{-4}$)
  * Standard Deviation ($\sigma$ / SD) ข้ามระดับความเข้มข้นของการดัดแปลง
  * Query Latency (< 50 ms), Peak RAM Usage (< 2 GB), Checkpoint Size (< 100k params)
  * การทดสอบนัยสำคัญทางสถิติด้วย **Paired Wilcoxon Signed-Rank Test** ($\alpha = 0.05$)

---

## 5. แผนผังและสถานะของไฟล์ในโครงการ (Artifacts Inventory)

| โฟลเดอร์ / ไฟล์ | รายละเอียด | สถานะปัจจุบัน |
| :--- | :--- | :---: |
| [RM_Hub.md](file:///run/media/resokath/Data/Project/Profession/RM/vault_RM/RM_Hub.md) | แดชบอร์ดกลางและสารบัญรวมลิงก์ทั้งหมดใน Obsidian Vault | **สมบูรณ์** |
| [Research Design_filled.docx](file:///run/media/resokath/Data/Project/Profession/RM/Research%20Design_filled.docx) | แบบฟอร์ม Research Design (PICOC, FINER, SMART, Matrix) | **สมบูรณ์** |
| [RM_RQ_filled.docx](file:///run/media/resokath/Data/Project/Profession/RM/RM_RQ_filled.docx) | เอกสารนิยาม Research Questions (RQs) | **สมบูรณ์** |
| [main.tex](file:///run/media/resokath/Data/Project/Profession/RM/vault_RM/03-proposal-latex/main.tex) | โครงร่างเล่มข้อเสนอโครงการวิจัยฉบับเต็มในรูปแบบ LaTeX | **อยู่ระหว่างจัดทำ / อัปเดต** |
| [reference.bib](file:///run/media/resokath/Data/Project/Profession/RM/vault_RM/03-proposal-latex/reference.bib) | ไฟล์บรรณานุกรม BibTeX | **มีโครงสร้างพื้นฐาน** |
| [02-presentation](file:///run/media/resokath/Data/Project/Profession/RM/vault_RM/02-presentation) | สไลด์นำเสนอ Mockup (Canva PPTX, PDF, เค้าโครงสองภาษา) | **สมบูรณ์** |
| [04-literature-papers](file:///run/media/resokath/Data/Project/Profession/RM/vault_RM/04-literature-papers) | สรุปเปเปอร์งานวิจัย 15 ฉบับ (2024–2026) พร้อมบทสังเคราะห์ Research Gap | **สมบูรณ์** |
| [source_RM-experimentalDesign.md](file:///run/media/resokath/Data/Project/Profession/RM/vault_RM/05-vault-notes/source_RM-experimentalDesign.md) | เอกสารแม่แบบระเบียบวิธีวิจัยและแผนการทดลองอย่างละเอียด | **สมบูรณ์** |

---

## 6. งานที่ดำเนินการแล้ว และสิ่งที่ต้องทำต่อ (Progress & Next Steps)

### ✅ สิ่งที่เสร็จสิ้นแล้ว (Completed)
- [x] กำหนดหัวข้อวิจัยและผ่านการหารือกับอาจารย์ที่ปรึกษา (อ.ปริศาน์ ผดุงเวียง)
- [x] สำรวจวรรณกรรมและสังเคราะห์ Research Gap จาก 15 เปเปอร์หลัก (2024–2026)
- [x] กรอกเอกสารแบบฟอร์มวิจัยครบถ้วน ([Research Design_filled.docx](file:///run/media/resokath/Data/Project/Profession/RM/Research%20Design_filled.docx) และ [RM_RQ_filled.docx](file:///run/media/resokath/Data/Project/Profession/RM/RM_RQ_filled.docx))
- [x] จัดทำ Mockup สไลด์นำเสนอโครงการวิจัย (PDF / Canva PPTX)
- [x] จัดโครงสร้างรวมศูนย์ใน Obsidian Vault ผ่าน [RM_Hub.md](file:///run/media/resokath/Data/Project/Profession/RM/vault_RM/RM_Hub.md)

### ⏳ งานที่กำลังดำเนินการและลำดับถัดไป (Pending / Next Actions)
1. **ปรับปรุงและตรวจสอบเล่ม LaTeX Proposal ([main.tex](file:///run/media/resokath/Data/Project/Profession/RM/vault_RM/03-proposal-latex/main.tex))**:
   - นำเนื้อหาจาก Research Design, RQs และ Literature Review เข้าบรรจุในแต่ละ Section ให้ครบถ้วนตามแบบฟอร์มคณะ
   - เพิ่มรายการอ้างอิงเปเปอร์ 15 ฉบับลงใน [reference.bib](file:///run/media/resokath/Data/Project/Profession/RM/vault_RM/03-proposal-latex/reference.bib)
2. **เตรียมสภาพแวดล้อมสำหรับการทดลอง (Implementation & Benchmarks)**:
   - ดาวน์โหลดและจัดเตรียม Subset ของ FMA-medium (10,000 แทร็ก)
   - สร้างสคริปต์สกัด Baseline (Dejavu, Chromaprint, NMFP Triplet)
   - พัฒนา Transformation Pipeline สำหรับสร้าง Unseen Chains A, B, และ C
3. **พัฒนาและทดสอบ Adapter**:
   - พัฒนาโมเดล Reliability-Gated Adapter บน PyTorch และ FAISS index
   - วัดผลการทดลองตามแผน 16 สัปดาห์ โดยให้ความสำคัญกับค่า Low SD ตามเกณฑ์
