# Robust Audio Fingerprinting for Unseen Transformation Combinations Using Musical Structure

> **Advisor:** ผศ. ดร.ปริศาน์ ผดุงเวียง (Asst. Prof. Dr. Prisan Padungweang)  
> **Core Axiom:** *"Robust topic MUST have low SD"*

---

## 📂 Project Architecture Overview (`src/`)

```
d:\Project\Profession\RM\
├── main.py                   # Main orchestration CLI (Dry-run, Train, Eval)
├── requirements.txt          # Python dependencies
├── src/
│   ├── config.py             # Hyperparameters, random seeds, paths, margin alpha=0.3
│   ├── data/
│   │   ├── split.py          # Strict Track-level split (Zero Data Leakage guarantee)
│   │   ├── augmentations.py  # Chains A, B, and C (Speed, Pitch, Noise, Reverb, Compound)
│   │   └── dataset.py        # TripletDataset (Anchor, Positive, Negative)
│   ├── features/
│   │   └── extractor.py      # 3-Branch Extractor (Acoustic Mel, Harmonic Chroma, Temporal Rhythm)
│   ├── models/
│   │   ├── backbone.py       # Frozen Audio Feature Extractor
│   │   ├── adapter.py        # Reliability-Gated Adapter (Gating Network + Modality Dropout p=0.2)
│   │   └── loss.py           # Triplet Margin Loss on Cosine Distance + Semi-hard Mining
│   └── evaluation/
│       ├── indexer.py        # Vector Database (FAISS / Matrix Cosine Similarity)
│       └── metrics.py        # Recall@1, MRR, Stability SD (sigma_severities), Wilcoxon Test
```

---

## 🚀 Quick Start & Dry-Run Verification

คุณสามารถรันคำสั่งจำลองระบบทั้ง Pipeline ได้ทันที (ทดสอบ Mock End-to-End โดยไม่ต้องโหลดไฟล์เสียงจริง):

```bash
python main.py --mode dry-run
```

### สิ่งที่ระบบจะทำงานและแสดงผล:
1. **Config Check:** ตรวจสอบ Parameter $\alpha=0.3$, $p=0.2$, 5 Seeds
2. **Split Hygiene:** ตรวจสอบการป้องกัน **Data Leakage ระดับ Track-Level**
3. **Feature Extraction:** จำลองการสกัดฟีเจอร์แยก 3 สาขา (Log-Mel, CQT Chroma, Onset Envelope)
4. **Adapter Forward:** แสดงค่าน้ำหนักความน่าเชื่อถือ ($\gamma_{\text{spec}}, \gamma_{\text{chroma}}, \gamma_{\text{rhythm}}$) และ L2-norm $= 1.0$
5. **Metric Learning Loss:** คำนวณ Triplet Margin Loss บนระยะ Cosine Distance
6. **Benchmark Table:** สรุปผลตารางเปรียบเทียบ Baseline vs. Proposed พร้อมพิสูจน์ค่า **Low SD** ($\sigma_{\text{severities}}$) ตามโจทย์ของอาจารย์

---

## 🎯 ตอบคำถามกรรมการสาย DL/ML ด้วยโครงสร้างโค้ด

| คำถามที่กรรมการอาจถาม | ไฟล์ที่ใช้ชี้แจงในโค้ด | คำตอบโดยสรุปจากโค้ด |
| :--- | :--- | :--- |
| **"โมเดลรวมฟีเจอร์ยังไง?"** | [`src/models/adapter.py`](file:///d:/Project/Profession/RM/src/models/adapter.py) | มี Gating Network คำนวณ Softmax ออกมาเป็น $\gamma_1, \gamma_2, \gamma_3$ คอยปรับน้ำหนักตามสภาพเสียง ไม่ได้ Concat แบบสถิต |
| **"Triplet Loss ทำงานยังไง?"** | [`src/models/loss.py`](file:///d:/Project/Profession/RM/src/models/loss.py) | วัดด้วย Cosine Distance ($1 - \text{sim}$) บีบระยะ Positive ให้น้อยกว่า Negative อย่างน้อยเท่ากับ Margin $\alpha=0.3$ |
| **"ป้องกัน Data Leakage ยังไง?"** | [`src/data/split.py`](file:///d:/Project/Profession/RM/src/data/split.py) | แบ่งระดับ Track ID ขาดจากกันแบบ Disjoint Sets 100% มีฟังก์ชัน `verify_zero_leakage()` เช็คก่อนเทรน |
| **"ทำไมผลถึงน่าเชื่อถือ?"** | [`src/evaluation/metrics.py`](file:///d:/Project/Profession/RM/src/evaluation/metrics.py) | วัดค่าการกระจายตัว $\sigma_{\text{severities}}$ ต่ำกว่าเดิม และทดสอบนัยสำคัญด้วย Paired Wilcoxon Test ($p < 0.05$) |

