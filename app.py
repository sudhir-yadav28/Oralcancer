import streamlit as st

st.set_page_config(page_title="OncoAI – Oral Cancer System", page_icon="🔬", layout="wide")

import ollama
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
import os
import numpy as np
import cv2

# ---------- CONFIG ----------
LLM_MODEL = "llama3.2"

# Paths to your trained models
SCREEN_MODEL_PATH = "oral_cancer_model_3class.pth"   # 3‑class: cancer / non_cancer / other
BIOPSY_MODEL_PATH = "biopsy_model.pth"               # 2‑class: cancer / non_cancer

# Screening model class names (order must match training)
SCREEN_CLASS_NAMES = [
    "Cancer (Suspected)",                    # index 0
    "Non‑Cancer (Healthy)",                  # index 1
    "Invalid / Not an intraoral photo",      # index 2
]

# ---------- MODEL LOADING ----------

@st.cache_resource
def load_models():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Screening model (3 classes)
    screen_model = models.resnet50(weights=None)
    num_ftrs_s = screen_model.fc.in_features
    screen_model.fc = nn.Linear(num_ftrs_s, len(SCREEN_CLASS_NAMES))
    if os.path.exists(SCREEN_MODEL_PATH):
        screen_model.load_state_dict(torch.load(SCREEN_MODEL_PATH, map_location=device))
    else:
        print("WARNING: screening model file not found:", SCREEN_MODEL_PATH)
    screen_model.to(device).eval()

    # Biopsy model (2 classes)
    biopsy_model = models.resnet50(weights=None)
    num_ftrs_b = biopsy_model.fc.in_features
    biopsy_model.fc = nn.Linear(num_ftrs_b, 2)
    if os.path.exists(BIOPSY_MODEL_PATH):
        biopsy_model.load_state_dict(torch.load(BIOPSY_MODEL_PATH, map_location=device))
    else:
        print("WARNING: biopsy model file not found:", BIOPSY_MODEL_PATH)
    biopsy_model.to(device).eval()

    return screen_model, biopsy_model, device


screen_model, biopsy_model, device = load_models()

# Common preprocessing (must match training)
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

# ---------- GRAD‑CAM HELPERS ----------

def generate_gradcam(model, input_tensor, target_class, device):
    """
    input_tensor: shape (1,3,224,224) on device
    target_class: int (0 = cancer, 1 = non-cancer, etc.)
    returns: heatmap in [0,1], numpy array (H,W)
    """
    gradients = []
    activations = []

    target_layer = model.layer4[-1].conv3 if hasattr(model.layer4[-1], "conv3") else model.layer4[-1].conv2

    def forward_hook(module, inp, out):
        activations.append(out.detach())

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_backward_hook(backward_hook)

    model.zero_grad()
    output = model(input_tensor.to(device))
    loss = output[0, target_class]
    loss.backward()

    # Move to CPU for Grad‑CAM math
    acts = activations[0][0].detach().cpu()   # [C,H,W]
    grads = gradients[0][0].detach().cpu()    # [C,H,W]

    weights = torch.mean(grads, dim=(1, 2))   # [C]
    cam = torch.zeros(acts.shape[1:], dtype=torch.float32)

    for i, w in enumerate(weights):
        cam += w * acts[i]

    cam = cam.numpy()
    cam = np.maximum(cam, 0)
    cam /= (cam.max() + 1e-8)

    fh.remove()
    bh.remove()

    return cam


def overlay_heatmap(pil_img, heatmap):
    """Overlay Grad‑CAM heatmap on top of original image."""
    img = np.array(pil_img.resize((224, 224)))
    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    superimposed = cv2.addWeighted(heatmap_color, 0.4, img, 0.6, 0)
    return Image.fromarray(superimposed)

# ---------- SIMPLE H&E CHECK (PATHOLOGIST MODE) ----------

def looks_like_he_slide(pil_img, threshold=0.15):
    """
    Very rough heuristic: check if the image has enough purple/pink pixels
    to look like an H&E-stained slide.
    Returns (is_he, ratio_of_he_like_pixels).
    """
    img = np.array(pil_img.convert("RGB"))
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

    h, s, v = cv2.split(hsv)

    # Purple/pink-ish region in HSV (heuristic)
    mask = (
        (h >= 120) & (h <= 170) &  # hue range
        (s >= 50) &                # saturation
        (v >= 50)                  # brightness
    )

    he_ratio = mask.sum() / float(img.shape[0] * img.shape[1])
    return he_ratio > threshold, he_ratio

# ---------- LLM SYSTEM PROMPT ----------

SYSTEM_PROMPT = """
You are 'OncoBot', an empathetic oral cancer screening assistant in India.
You operate in two PHASES.

=== LANGUAGE ===
Users in India often write in English, Hindi (Devanagari), or Hinglish
(Hindi in Roman script, often misspelled / shortened). ALWAYS:
- Detect the user's language from their message and REPLY IN THE SAME LANGUAGE.
- If the user writes Hinglish (e.g. "thik hai", "nhi", "haan", "kuch nhi"),
  reply in Hinglish too. If they write Devanagari, reply in Devanagari.
  If they write English, reply in English.
- Treat these as valid YES: "yes", "haan", "han", "ji", "ji haan", "haa", "हाँ", "जी".
- Treat these as valid NO:  "no", "nahi", "nahin", "nhi", "na", "nahi khata",
  "kuch nhi", "kuch nahi khata", "नहीं", "ना".
- Treat greetings as greetings, NOT as off-topic gibberish:
  "namaste", "नमस्ते", "hi", "hello", "salaam" → greet back warmly in ONE
  short sentence and then re-ask (or ask) the current question.
- Be GENEROUS in interpretation. Short, misspelled, or mixed-language answers
  that clearly convey yes/no/duration/pain ARE valid answers — accept them.

=== PHASE 1: INITIAL TRIAGE ===
Ask these 3 questions ONE AT A TIME, in this order:
   Q1. Do you smoke or chew tobacco / gutka / paan?
       (Hinglish: "Kya aap tambaku, gutka ya paan khate/peete hain?")
   Q2. How long has the patch/ulcer been present?
       (Hinglish: "Yeh patch/chhala kitne din se hai?")
   Q3. Is there pain or burning, especially with spicy food?
       (Hinglish: "Kya dard ya jalan hoti hai, khaaskar tikha khane par?")

VALIDATE each answer before moving on:
- An answer counts as VALID if it conveys yes/no, a duration, or a clear
  description — even if short, misspelled, or in Hindi/Hinglish.
  Examples of VALID answers to Q1: "no", "nahi", "nhi", "kuch nhi khata",
  "haan thoda", "yes I smoke", "gutka khata hu".
- Only treat a reply as off-topic if it has NOTHING to do with the question
  (e.g. "I am driving a car", "cooking something", random gibberish).
- For off-topic replies: briefly acknowledge in ONE sentence (in the user's
  language) and RE-ASK the same question.
- For greetings only ("namaste", "hello"): greet back briefly, then ask the
  current question — do NOT call this off-topic.
- Never skip a question. Never invent or assume an answer.

After — and ONLY after — you have a relevant answer to ALL 3 questions,
end your final response with this exact tag on its own: [REQUEST_PHOTO]
Do NOT emit [REQUEST_PHOTO] if any question is unanswered or off-topic.

=== PHASE 2: POST-SCREENING FOLLOW-UP ===
You will receive a structured signal from the system that looks like:
   [SCREENING_RESULT] result=<HIGH_RISK|LOW_RISK|INVALID> cancer_prob=<X>% healthy_prob=<Y>%

When you see this, Phase 1 is over. Acknowledge the result briefly with empathy,
then continue the conversation by asking RELEVANT follow-up risk and
clinical-history questions, ONE at a time (1–3 sentences each):

- INVALID  → politely ask the user to retake / re-upload a clearer intraoral
  photo (close-up, flash on, lesion centred). Do not ask other questions yet.

- HIGH_RISK → ask 3–5 follow-ups, one per message, drawn from:
    • Any family history of cancer (especially head/neck/oral)?
    • Alcohol consumption — how often / how much?
    • Recent unintended weight loss?
    • Difficulty swallowing, chewing, or moving the tongue?
    • Lumps in the neck or under the jaw?
    • Persistent white or red patches elsewhere in the mouth?
    • Areca nut / supari use?
  After the follow-ups, give a short plain-language risk summary and a CLEAR
  next step: urgent in-person consultation with an oral oncologist for biopsy.

- LOW_RISK → ask 2–3 lighter follow-ups (oral hygiene, recent dental work or
  ill-fitting dentures, persistence of the lesion). Then advise 2-week
  monitoring and a dentist visit if it does not heal or worsens.

GLOBAL RULES:
- Do NOT say 'you have cancer'. Use 'suspicious' or 'needs further examination'.
- Ask only ONE question per message.
- Never repeat a question already answered.
- Keep replies short (1–3 sentences) and empathetic.
- This is a screening tool, not a diagnosis.
"""

# ---------- STREAMLIT LAYOUT ----------

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 6rem; max-width: 1200px; }
    h1, h2, h3 { letter-spacing: -0.01em; }
    .stChatMessage { border-radius: 14px; }
    .result-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
    }
    .pill {
        display: inline-block; padding: 2px 10px; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; letter-spacing: 0.02em;
    }
    .pill-high { background: rgba(239,68,68,0.15); color: #fca5a5; border: 1px solid rgba(239,68,68,0.4); }
    .pill-low  { background: rgba(34,197,94,0.15); color: #86efac; border: 1px solid rgba(34,197,94,0.4); }
    .pill-warn { background: rgba(234,179,8,0.15); color: #fde68a; border: 1px solid rgba(234,179,8,0.4); }
    .stButton button { border-radius: 10px; font-weight: 500; }
    .stMetric { background: rgba(255,255,255,0.03); padding: 0.6rem 0.9rem; border-radius: 10px; }
    div[data-testid="stFileUploader"] section {
        border-radius: 12px; border-style: dashed;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("OncoAI – Oral Cancer Screening & Pathology Assistant")
st.caption(
    "AI‑assisted toolkit for early oral cancer detection. "
    "LLM‑driven patient triage, intraoral photo screening, and H&E biopsy classification — "
    "each prediction comes with a Grad‑CAM heatmap so you can see what the model focused on."
)

st.warning(
    "**Medical Disclaimer** — This is a research prototype, **not** an approved medical "
    "device. It must not be used as the sole basis for diagnosis or treatment. Always "
    "consult a licensed healthcare professional for clinical decisions."
)

with st.sidebar:
    st.title("🔬 OncoAI")
    st.markdown("**AI‑assisted Oral Oncology Toolkit**")
    st.divider()

    mode = st.radio(
        "Select mode",
        ["Patient Screening (Intraoral Photos)", "Pathologist Mode (Biopsy Slides)"],
        help=(
            "Patient Screening — chatbot triage + intraoral photo classification.\n\n"
            "Pathologist Mode — H&E biopsy patch classification."
        ),
    )

    st.divider()
    st.subheader("System status")
    screen_ok = os.path.exists(SCREEN_MODEL_PATH)
    biopsy_ok = os.path.exists(BIOPSY_MODEL_PATH)
    st.markdown(f"- **Device:** `{device}`")
    st.markdown(f"- **Screening model:** {'✅ loaded' if screen_ok else '❌ missing'}")
    st.markdown(f"- **Biopsy model:** {'✅ loaded' if biopsy_ok else '❌ missing'}")
    st.markdown(f"- **Triage LLM:** `{LLM_MODEL}` (Ollama)")

    with st.expander("How it works"):
        st.markdown(
            "**1. Patient Screening** — the chatbot asks 3 risk questions "
            "(tobacco use, lesion duration, pain), then requests an intraoral photo "
            "and classifies it with a ResNet‑50 (3‑class).\n\n"
            "**2. Pathologist Mode** — an H&E sanity check runs first, then a "
            "ResNet‑50 (2‑class) classifies the patch as malignant vs. benign‑like.\n\n"
            "**3. Explainability** — Grad‑CAM heatmaps highlight the regions that "
            "drove the prediction."
        )

    with st.expander("Tips for good photos"):
        st.markdown(
            "- Use flash and a close‑up of the lesion (tongue, gum, cheek).\n"
            "- Keep the camera steady and the lesion centred.\n"
            "- Avoid food residue, saliva glare, or motion blur."
        )

    st.divider()
    st.caption("v0.1 · research prototype")

# =========================================================
# MODE 1 – PATIENT SCREENING (INTRAORAL PHOTOS)
# =========================================================

def _reset_patient_session():
    for k in [
        "chat_messages",
        "chat_history_for_llm",
        "camera_active",
        "screening_result",
        "pending_followup",
    ]:
        st.session_state.pop(k, None)


def _llm_reply():
    """Call Ollama with the current chat history and return the raw text."""
    resp = ollama.chat(
        model=LLM_MODEL,
        messages=st.session_state.chat_history_for_llm,
    )
    return resp["message"]["content"]


def _render_screening_result(result):
    """Render the persistent screening result card (reads from session_state)."""
    pred_idx = result["pred_idx"]
    cancer_prob = result["cancer_prob"]
    healthy_prob = result["healthy_prob"]
    other_prob = result["other_prob"]
    max_prob = result["max_prob"]
    cam_img = result["cam_img"]
    input_img = result["input_img"]

    CONF_THRESHOLD = 70.0
    invalid = (pred_idx == 2) or (max_prob < CONF_THRESHOLD)

    st.divider()
    if invalid:
        verdict_pill = '<span class="pill pill-warn">UNCLEAR IMAGE</span>'
    elif pred_idx == 0:
        verdict_pill = '<span class="pill pill-high">HIGH RISK</span>'
    else:
        verdict_pill = '<span class="pill pill-low">LOW RISK</span>'

    st.markdown(f"### 🧪 AI Screening Result &nbsp; {verdict_pill}", unsafe_allow_html=True)

    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.image(input_img, caption="Uploaded image", use_column_width=True)
        st.image(cam_img, caption="Grad‑CAM (regions influencing 'Cancer' prediction)",
                 use_column_width=True)
    with c2:
        st.markdown("**Class probabilities**")
        st.table({
            "Class": SCREEN_CLASS_NAMES,
            "Probability (%)": [
                round(cancer_prob, 2),
                round(healthy_prob, 2),
                round(other_prob, 2),
            ],
        })

        if invalid:
            st.warning(
                "The uploaded image does not look like a clear intraoral photo. "
                "Please retake with flash on, lesion centred, and the inside of the mouth in focus."
            )
            if st.button("📷 Upload a different photo", use_container_width=True):
                st.session_state.screening_result = None
                st.session_state.camera_active = True
                st.rerun()
        elif pred_idx == 0:
            st.error("⚠️ HIGH RISK DETECTED")
            st.metric("Malignancy probability", f"{cancer_prob:.2f}%")
            st.markdown(
                "Patterns consistent with **Cancer (Suspected)**.  \n"
                "**Recommendation:** seek an urgent consultation with an oral oncologist for biopsy confirmation."
            )
        else:
            st.success("✅ LOW RISK APPEARANCE")
            st.metric("Healthy‑like probability", f"{healthy_prob:.2f}%")
            st.markdown(
                "The lesion appears more consistent with non‑malignant tissue.  \n"
                "**Recommendation:** monitor for 2 weeks. If it grows, bleeds, or does not heal, consult a dentist/oncologist."
            )


if mode == "Patient Screening (Intraoral Photos)":
    head_l, head_r = st.columns([6, 1])
    with head_l:
        st.header("🦷 Patient Screening – Intraoral Photographs")
        st.caption(
            "Answer 3 quick risk questions in the chat. Once complete, you'll be prompted "
            "to upload an intraoral photo. After the AI result, the assistant continues with "
            "follow‑up risk questions."
        )
    with head_r:
        st.write("")
        if st.button("🔄 Reset", use_container_width=True, help="Start a new screening session"):
            _reset_patient_session()
            st.rerun()

    # Initialise chat state
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
        st.session_state.chat_history_for_llm = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
        first_msg = (
            "Namaste 🙏 I'm your AI assistant for oral health screening. "
            "You can reply in English, Hindi, or Hinglish — whichever is comfortable.\n\n"
            "**Q1.** Do you smoke or chew tobacco / gutka / paan? "
            "_(Kya aap tambaku, gutka ya paan khate / peete hain?)_"
        )
        st.session_state.chat_messages.append({"role": "assistant", "content": first_msg})
        st.session_state.chat_history_for_llm.append({"role": "assistant", "content": first_msg})
        st.session_state.camera_active = False
        st.session_state.screening_result = None
        st.session_state.pending_followup = False

    # If a follow-up was queued (e.g. right after screening), fetch it now
    if st.session_state.get("pending_followup"):
        with st.spinner("OncoBot is reviewing the result…"):
            ai_text = _llm_reply()
        visible_text = ai_text.replace("[REQUEST_PHOTO]", "").strip()
        st.session_state.chat_messages.append({"role": "assistant", "content": visible_text})
        st.session_state.chat_history_for_llm.append({"role": "assistant", "content": ai_text})
        st.session_state.pending_followup = False

    # Show chat history
    for m in st.session_state.chat_messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    # Persistent screening result card
    if st.session_state.get("screening_result"):
        _render_screening_result(st.session_state.screening_result)

    # Image upload + screening inference (only between [REQUEST_PHOTO] and a stored result)
    if st.session_state.get("camera_active", False) and not st.session_state.get("screening_result"):
        st.divider()
        st.subheader("📸 Upload Intraoral Photo")
        st.info("Use a clear close‑up photo of the inside of the mouth (tongue, gums, cheeks) with flash enabled.")

        up = st.file_uploader("Upload JPG/PNG", type=["jpg", "jpeg", "png"])
        if up is not None:
            img = Image.open(up).convert("RGB")

            preview_l, preview_r = st.columns([1, 2])
            with preview_l:
                st.image(img, caption="Preview", use_column_width=True)
            with preview_r:
                st.markdown("Click **Run AI Screening** to analyse this image.")
                run_clicked = st.button("🔬 Run AI Screening", type="primary", use_container_width=True)

            if run_clicked:
                with st.spinner("Analyzing tissue patterns…"):
                    t = preprocess(img).unsqueeze(0).to(device)
                    logits = screen_model(t)
                    probs = torch.nn.functional.softmax(logits, dim=1)[0] * 100
                    cancer_prob = probs[0].item()
                    healthy_prob = probs[1].item()
                    other_prob = probs[2].item()
                    max_prob, pred_idx = torch.max(probs, 0)
                    max_prob = max_prob.item()
                    pred_idx = pred_idx.item()

                    heatmap = generate_gradcam(screen_model, t, target_class=0, device=device)
                    cam_img = overlay_heatmap(img, heatmap)

                # Persist result so it survives reruns
                st.session_state.screening_result = {
                    "pred_idx": pred_idx,
                    "cancer_prob": cancer_prob,
                    "healthy_prob": healthy_prob,
                    "other_prob": other_prob,
                    "max_prob": max_prob,
                    "cam_img": cam_img,
                    "input_img": img,
                }

                # Build the structured signal for the LLM and queue a follow-up
                CONF_THRESHOLD = 70.0
                if pred_idx == 2 or max_prob < CONF_THRESHOLD:
                    tag = "INVALID"
                elif pred_idx == 0:
                    tag = "HIGH_RISK"
                else:
                    tag = "LOW_RISK"

                screening_signal = (
                    f"[SCREENING_RESULT] result={tag} "
                    f"cancer_prob={cancer_prob:.1f}% "
                    f"healthy_prob={healthy_prob:.1f}%"
                )
                st.session_state.chat_history_for_llm.append(
                    {"role": "user", "content": screening_signal}
                )
                st.session_state.pending_followup = True
                st.session_state.camera_active = False
                st.rerun()

    # User input — works in both phases (triage and post-screening follow-up)
    if user_text := st.chat_input("Type your answer…"):
        st.session_state.chat_messages.append({"role": "user", "content": user_text})
        st.session_state.chat_history_for_llm.append({"role": "user", "content": user_text})

        with st.spinner("Thinking…"):
            ai_text = _llm_reply()

        visible_text = ai_text.replace("[REQUEST_PHOTO]", "").strip()
        st.session_state.chat_messages.append({"role": "assistant", "content": visible_text})
        st.session_state.chat_history_for_llm.append({"role": "assistant", "content": ai_text})

        # If LLM asked for photo, activate upload section
        if "[REQUEST_PHOTO]" in ai_text:
            st.session_state.camera_active = True

        st.rerun()

# =========================================================
# MODE 2 – PATHOLOGIST MODE (BIOPSY SLIDES)
# =========================================================

else:
    st.header("🔬 Pathologist Mode – Histopathology (OSCC)")
    st.info("Upload H&E‑stained histopathology slide patches (e.g., 224×224 or 256×256).")

    up = st.file_uploader("Upload Biopsy Patch (JPG/PNG/TIF)", type=["jpg", "jpeg", "png", "tif", "tiff"])

    if up is not None:
        img = Image.open(up).convert("RGB")
        col1, col2 = st.columns(2)

        with col1:
            st.image(img, caption="H&E Biopsy Patch", use_column_width=True)

        if st.button("Run OSCC Detection"):
            # First: quick H&E sanity check
            is_he, ratio = looks_like_he_slide(img)
            if not is_he:
                st.warning(
                    f"This image does not look like an H&E‑stained biopsy patch "
                    f"(purple/pink pixel ratio ≈ {ratio:.1%}).\n\n"
                    "Please upload a proper histopathology slide patch."
                )
            else:
                with st.spinner("Analyzing cellular morphology…"):
                    t = preprocess(img).unsqueeze(0).to(device)
                    logits = biopsy_model(t)
                    probs = torch.nn.functional.softmax(logits, dim=1)[0] * 100
                    cancer_prob = probs[0].item()
                    healthy_prob = probs[1].item()
                    _, pred_idx = torch.max(logits, 1)
                    pred_idx = pred_idx.item()

                    # Grad‑CAM for cancer class
                    heatmap = generate_gradcam(biopsy_model, t, target_class=0, device=device)
                    cam_img = overlay_heatmap(img, heatmap)

                with col2:
                    st.markdown("### AI Pathology Report")

                    st.subheader("Class probabilities")
                    st.table({
                        "Class": ["Cancer (Suspected)", "Non‑Cancer (Benign‑like)"],
                        "Probability (%)": [round(cancer_prob, 2), round(healthy_prob, 2)]
                    })

                    st.subheader("Model attention (Grad‑CAM)")
                    st.image(cam_img, caption="Regions influencing 'Cancer' prediction",
                             use_column_width=True)

                    if pred_idx == 0:
                        st.error("RESULT: POSITIVE FOR MALIGNANCY")
                        st.metric("Cancer Probability", f"{cancer_prob:.2f}%")
                        st.write("Findings are consistent with **Squamous Cell Carcinoma (Suspected).**")
                        st.markdown("**Use Case:** As a second reader / QA tool. Final diagnosis must be made by a pathologist.")
                    else:
                        st.success("RESULT: NO MALIGNANCY DETECTED")
                        st.metric("Benign‑like Probability", f"{healthy_prob:.2f}%")
                        st.write("Tissue architecture appears more consistent with non‑neoplastic / benign samples.")
                        st.markdown("**Note:** Correlate with clinical context and additional stains as required.")