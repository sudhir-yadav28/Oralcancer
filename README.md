# OncoAI — Oral Cancer Screening & Pathology Assistant

AI-assisted toolkit for early oral cancer detection. It combines an LLM-driven
patient triage chatbot, a ResNet-50 intraoral photo screener, and a separate
ResNet-50 H&E biopsy patch classifier. Every prediction comes with a Grad-CAM
heatmap so you can see what the model focused on.

> ⚠️ **Disclaimer** — research prototype, **not** an approved medical device.
> Do not use as the sole basis for diagnosis or treatment. Always consult a
> licensed clinician.

---

## Features

- **Patient Screening mode** — bilingual (English / Hindi / Hinglish) chatbot
  asks 3 quick risk questions, then accepts an intraoral photo and returns:
  - 3-class probabilities (Cancer / Non-Cancer / Invalid)
  - Grad-CAM heatmap
  - Plain-language verdict (HIGH RISK / LOW RISK / UNCLEAR)
  - Automatic follow-up questions (family history, alcohol, weight loss,
    neck lumps, etc.) and a final recommendation.
- **Pathologist mode** — H&E biopsy patch classification (Cancer vs Benign-like)
  with a sanity check that rejects non-H&E images, plus Grad-CAM.
- **Local LLM** via [Ollama](https://ollama.com) — no patient data leaves the machine.

---

## Project layout

```
app.py                           # Streamlit app (both modes)
train_model.py                   # 2-class screening trainer (legacy)
train_screening_3class.py        # 3-class screening trainer (current)
train_biopsy.py                  # Biopsy model trainer
evaluate_screening.py            # Eval for 2-class screener
evaluate_screening_3class.py     # Eval for 3-class screener
requirements.txt
```

Trained weights and datasets are **not** in this repo (see below).

---

## Quick start

### 1. Clone and install

```bash
git clone https://github.com/sudhir-yadav28/Oralcancer.git
cd Oralcancer
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Install & run Ollama

```bash
# https://ollama.com/download
ollama pull llama3.2
ollama serve            # runs on :11434
```

### 3. Get the model weights

The trained `.pth` files are gitignored (~90 MB each). Place these two files
in the project root:

| File                              | Purpose                                  |
|-----------------------------------|------------------------------------------|
| `oral_cancer_model_3class.pth`    | 3-class intraoral screening (ResNet-50)  |
| `biopsy_model.pth`                | 2-class H&E biopsy patch (ResNet-50)     |

Either copy them from a teammate, or train your own (see **Training** below).

### 4. Run the app

```bash
streamlit run app.py
```

Open <http://localhost:8501>.

---

## Training your own models

You'll need datasets organised as `ImageFolder` directories:

```
dataset/                  # 3-class screening
  ├── cancer/
  ├── non_cancer/
  └── other/

dataset_biopsy/           # 2-class biopsy
  ├── cancer/
  └── non_cancer/
```

Then:

```bash
python train_screening_3class.py    # produces oral_cancer_model_3class.pth
python train_biopsy.py              # produces biopsy_model.pth
```

Evaluate:

```bash
python evaluate_screening_3class.py
```

---

## Configuration

Top of [`app.py`](app.py):

```python
LLM_MODEL = "llama3.2"
SCREEN_MODEL_PATH = "oral_cancer_model_3class.pth"
BIOPSY_MODEL_PATH = "biopsy_model.pth"
```

Change `LLM_MODEL` to any Ollama-served model (e.g. `llama3.1:8b-instruct`,
`qwen2.5:7b-instruct`) — larger models tend to follow Hindi/Hinglish
instructions more reliably.

---

## Tech stack

- **Frontend / app**: Streamlit
- **Vision models**: PyTorch + torchvision (ResNet-50)
- **Explainability**: Grad-CAM (custom implementation in `app.py`)
- **LLM triage**: Ollama (local inference)
- **Image ops**: Pillow, OpenCV, NumPy

---

## License

Research / educational use. No clinical use without proper validation
and regulatory approval.
