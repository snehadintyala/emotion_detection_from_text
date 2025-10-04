# Emotion Detection from Text (GoEmotions)

Multi-label DistilBERT app that tags short English text with **27 emotions + neutral**.  
Fine-tuned on **GoEmotions**, served with a minimal **Flask** UI, and calibrated with **per-class thresholds**.

---

### 🎥 45 second Demo

[![Watch the demo](docs/thumbnail.png)](https://www.loom.com/share/a5e5757d2db54d4b8c74bad7d325dfab?sid=cd82a63e-30d0-46d7-86c3-6d0f42a484ba)



> **Metrics (validation on GoEmotions)** — Micro-F1: **0.596** · Macro-F1: **0.500** · AUROC (micro): **0.955**  
> Strong classes: **gratitude (F1=0.91)**, **amusement (0.83)**, **love (0.80)**, **admiration (0.69)**  
> Challenging classes: **relief (0.00)**, **realization (0.24)**, **nervousness (0.23)**

---

## Features
- ✅ **Multi-label outputs** (e.g., joy + optimism)  
- ✅ **DistilBERT** fine-tuned on GoEmotions  
- ✅ **Flask** web UI (copy-paste text or click sample examples)  
- ✅ **Per-class thresholding** to balance precision/recall per emotion  

---

## Quickstart (Run the App)
```bash
git clone https://github.com/snehadintyala/emotion_detection_from_text.git
cd emotion_detection_from_text
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate
pip install -r requirements.txt

# launch Flask UI
cd src
python app/app.py
# open http://127.0.0.1:5000
