🌿 SaathiAI — Your Offline Health Companion

Bridging the healthcare information gap for communities excluded by language, literacy, geography,conflict and connectivity across Northeast India

🎯 The Problem

In remote districts of Assam, Manipur,Tripura and across Northeast India:

- An **ASHA worker** may be the only healthcare contact for hundreds of families
- The nearest PHC can be **4–6 hours away — or completely cut off** during floods or conflict
- **No internet connectivity** is available in these areas
- Health workers operate in **5+ languages** — but all medical AI tools are English-only
- A child with severe diarrhea and sunken eyes needs guidance **right now**, not when connectivity returns

*SaathiAI* (সাথী = Companion) is built to solve this.

🌿 What SaathiAI Does

SaathiAI is a **fully offline, multilingual clinical decision support tool** that runs on a standard laptop with no internet connection. It gives ASHA workers, ANM nurses, Village Health Workers, and community members:

- **Structured triage assessments** — urgency level, immediate actions, red flags, referral decision
- **Responses grounded in CMDT** (Current Medical Diagnosis & Treatment) via local RAG
- **5 language support** — English, Assamese, Bengali, Hindi, and Meitei
- **Translated UI** — the entire form interface switches language, not just the output
- **WHO IMNCI + NHM protocol anchoring** — responses follow real Indian health guidelines

 🏗️ Technical Architecture

```
User Input (any of 5 languages)
        ↓
  Streamlit UI (fully translated per language)
        ↓
  Query Translation → English (deep-translator, for RAG accuracy)
        ↓
  ChromaDB Vector Search → Top 4 CMDT passages retrieved
        ↓
  Prompt Builder → CMDT context + WHO/IMNCI/NHM protocols injected
        ↓
  Gemma 4 (gemma-4-E2B-it-Q4_K_M, 4-bit quantized, via Ollama)
        ↓
  Structured Clinical Response (in selected language)
        ↓
  CMDT page citations shown to user
```

 **Key Technical Choices**

| Component | Choice | Reason |
|---|---|---|
| LLM | Gemma 4 E2B Q4_K_M | Runs on CPU, 3.1GB, fully offline |
| Inference | Ollama | Local model serving, no internet |
| Vector DB | ChromaDB (persistent) | Local, no server needed |
| Embeddings | all-MiniLM-L6-v2 | 80MB, CPU-only, fast |
| PDF parsing | PyMuPDF | Best for medical text/tables |
| Translation | deep-translator | RAG query normalisation |
| UI | Streamlit | Rapid deployment, low overhead |

---

## 🗣️ Languages Supported

| Language | UI | Output | Disclaimer |
|---|---|---|---|
| English | ✅ | ✅ | ✅ |
| Assamese (অসমীয়া) | ✅ | ✅ | ✅ |
| Bengali (বাংলা) | ✅ | ✅ | ✅ |
| Hindi (हिंदी) | ✅ | ✅ | ✅ |
| Meitei (মৈতৈলোন্) | ✅ | ✅ | ✅ |

---

## 📋 Features

- **🩺 Structured Triage Form** — age, sex, symptoms, vitals, distance to facility, available resources
- **💬 Free Consultation Mode** — open-ended clinical questions in any language
- **📚 CMDT RAG** — 19,729 indexed chunks, page citations in every response
- **🔴 Urgency Classification** — CRITICAL / URGENT / STABLE
- **🏥 Referral Decision** — stay and manage / refer to PHC / refer to CHC or hospital
- **⚡ Fully Offline** — no internet, no cloud, no data leaves the device
- **🔒 Privacy First** — all processing local, no patient data transmitted

---

## 🚀 Setup Instructions

### Prerequisites
- Windows 10/11 laptop (8GB RAM minimum, 16GB recommended)
- Python 3.11+
- [Ollama](https://ollama.ai) installed

### Step 1 — Download the model
Download `gemma-4-E2B-it-Q4_K_M.gguf` and place it in the project folder.
(Available from HuggingFace: `bartowski/gemma-4-E2B-it-GGUF`)

### Step 2 — Install dependencies
```bash
pip install streamlit ollama pymupdf sentence-transformers chromadb deep-translator
```

### Step 3 — Create the Ollama model
```bash
ollama create saathi -f Modelfile
```

### Step 4 — Launch SaathiAI
```bash
streamlit run app.py
```

### Step 5 — Index your medical reference (first time only)
- In the sidebar, upload your CMDT PDF
- Indexing takes ~5–10 minutes and is saved permanently to `./chroma_db/`
- All subsequent launches load instantly from disk

---

## 📁 Repository Structure

```
SaathiAI/
├── app.py          # Main Streamlit application
├── Modelfile       # Ollama model config with IMNCI/NHM system prompt
├── .gitignore      # Excludes model, chroma_db, PDF from repo
└── README.md       # This file
```

**Not in repo (too large, generated locally):**
- `gemma-4-E2B-it-Q4_K_M.gguf` — download separately
- `chroma_db/` — generated on first run after PDF upload
- CMDT PDF — user-provided medical reference

---

## 🏥 Clinical Protocols Followed

- **WHO IMNCI** — Integrated Management of Neonatal and Childhood Illness
- **ICMR** — Indian Council of Medical Research protocols
- **NHM** — National Health Mission field manuals
- **JSY** — Janani Suraksha Yojana maternal referral guidelines
- **RBSK** — Rashtriya Bal Swasthya Karyakram child health screening
- **WHO ORS/Zinc** — Diarrhea management protocol
- **WHO ABCDE** — Emergency triage framework


## 🌏 Why Northeast India

This tool is built **from inside the problem** — by someone from NorthEast India, for thecommunities that are consistently left behind by mainstream AI health tools:

- Manipur's ongoing conflict has displaced healthcare infrastructure
- ASHA workers — the backbone of India's rural health system — have no AI tools in their languages
- Floods regularly cut off entire districts for days, making offline-first not optional but essential


## ⚠️ Disclaimer

SaathiAI provides clinical **support only** — not diagnosis or prescription. All outputs should be validated by qualified medical professionals. In life-threatening emergencies, call **108** (India ambulance service) immediately.


*SaathiAI — Because every community deserves a health companion, wherever they are.*
