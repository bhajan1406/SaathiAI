import streamlit as st
import ollama
import os
import hashlib
import json
from deep_translator import GoogleTranslator

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SaathiAI — Your Offline Health Companion",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0f1117; }
    [data-testid="stSidebar"] {
        background-color: #1a1f2e;
        border-right: 1px solid #2d3748;
    }
    .header-banner {
        background: linear-gradient(135deg, #1a4a2e 0%, #0d2818 100%);
        border: 1px solid #2d6a4f;
        border-radius: 12px;
        padding: 22px 26px;
        margin-bottom: 20px;
    }
    .header-banner h1 { color: #52b788; font-size: 2rem; margin: 0 0 4px 0; }
    .header-banner .tagline { color: #95d5b2; margin: 0 0 10px 0; font-size: 0.95rem; }
    .header-banner .mission { color: #74c69d; font-size: 0.82rem; font-style: italic; margin: 0 0 10px 0; }
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-top: 4px;
        margin-right: 6px;
    }
    .badge-offline { background-color: #1e3a2f; border: 1px solid #52b788; color: #52b788; }
    .badge-rag     { background-color: #1a2a3a; border: 1px solid #4299e1; color: #90cdf4; }
    .badge-lang    { background-color: #2d1f4a; border: 1px solid #9f7aea; color: #d6bcfa; }
    .disclaimer-box {
        background-color: #2d1b00;
        border-left: 4px solid #f6ad55;
        border-radius: 6px;
        padding: 12px 16px;
        margin-bottom: 16px;
        color: #fbd38d;
        font-size: 0.85rem;
    }
    .rag-context-box {
        background-color: #0d1f2d;
        border: 1px solid #2b6cb0;
        border-left: 4px solid #4299e1;
        border-radius: 6px;
        padding: 10px 14px;
        margin: 8px 0 12px 0;
        color: #90cdf4;
        font-size: 0.78rem;
        line-height: 1.5;
    }
    .rag-context-box b { color: #63b3ed; }
    .section-header {
        color: #52b788;
        font-size: 1rem;
        font-weight: 700;
        margin: 16px 0 8px 0;
        padding-bottom: 4px;
        border-bottom: 1px solid #2d3748;
    }
    .chat-user {
        background-color: #1e3a5f;
        border-radius: 10px 10px 2px 10px;
        padding: 12px 16px;
        margin: 8px 0;
        color: #bee3f8;
        border: 1px solid #2b6cb0;
    }
    .chat-assistant {
        background-color: #1a2e1a;
        border-radius: 10px 10px 10px 2px;
        padding: 12px 16px;
        margin: 8px 0;
        color: #c6f6d5;
        border: 1px solid #276749;
    }
    .chat-label {
        font-size: 0.72rem;
        font-weight: 600;
        margin-bottom: 4px;
        opacity: 0.7;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .index-status-ok {
        background-color: #1a2e1a;
        border: 1px solid #52b788;
        border-radius: 8px;
        padding: 8px 12px;
        color: #68d391;
        font-size: 0.82rem;
        margin-bottom: 8px;
    }
    .index-status-warn {
        background-color: #2d1b00;
        border: 1px solid #f6ad55;
        border-radius: 8px;
        padding: 8px 12px;
        color: #fbd38d;
        font-size: 0.82rem;
        margin-bottom: 8px;
    }
    .about-box {
        background-color: #0d1f2d;
        border: 1px solid #2b4a6a;
        border-radius: 8px;
        padding: 12px 14px;
        color: #90cdf4;
        font-size: 0.78rem;
        line-height: 1.7;
    }
    .about-box b { color: #63b3ed; }
    .stButton > button {
        background-color: #1a2e1a !important;
        border: 1px solid #2d6a4f !important;
        color: #95d5b2 !important;
        border-radius: 8px !important;
        font-size: 0.82rem !important;
        padding: 6px 10px !important;
        width: 100% !important;
        text-align: left !important;
    }
    .stButton > button:hover {
        background-color: #1e3d22 !important;
        border-color: #52b788 !important;
        color: #c6f6d5 !important;
    }
    .stTextArea textarea {
        background-color: #1a1f2e !important;
        border: 1px solid #2d3748 !important;
        color: #e2e8f0 !important;
        border-radius: 8px !important;
    }
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding-top: 1rem; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
CHROMA_DIR      = "./chroma_db"
PDF_HASH_FILE   = "./cmdt_hash.json"
COLLECTION_NAME = "cmdt_medical"
CHUNK_SIZE      = 600
CHUNK_OVERLAP   = 80
TOP_K           = 4
MODEL_NAME      = "saathi"   # ← updated from rural-medic

# ── Translation helper ────────────────────────────────────────────────────────
def translate_query(text: str) -> str:
    try:
        return GoogleTranslator(source='auto', target='en').translate(text)
    except Exception:
        return text

# ── RAG helpers ───────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource(show_spinner=False)
def load_chroma():
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
    except Exception:
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
    return client, collection

def load_stored_hash() -> str:
    if os.path.exists(PDF_HASH_FILE):
        with open(PDF_HASH_FILE) as f:
            return json.load(f).get("hash", "")
    return ""

def save_hash(h: str):
    with open(PDF_HASH_FILE, "w") as f:
        json.dump({"hash": h}, f)

def chunk_text(text: str):
    chunks, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunks.append(text[start:end])
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks

def index_pdf(pdf_path: str, collection, embedder, progress_bar=None):
    import fitz
    doc   = fitz.open(pdf_path)
    total = len(doc)
    all_chunks, all_ids, all_metas = [], [], []
    for page_num in range(total):
        if progress_bar:
            progress_bar.progress(int(page_num / total * 75),
                                  text=f"Reading page {page_num+1}/{total}...")
        text = doc[page_num].get_text("text").strip()
        if len(text) < 50:
            continue
        for i, chunk in enumerate(chunk_text(text)):
            all_chunks.append(chunk)
            all_ids.append(f"p{page_num}_c{i}")
            all_metas.append({"page": page_num + 1, "source": "CMDT"})
    if progress_bar:
        progress_bar.progress(78, text="Generating embeddings — please wait...")
    batch_size = 128
    for i in range(0, len(all_chunks), batch_size):
        b_chunks = all_chunks[i:i+batch_size]
        b_ids    = all_ids[i:i+batch_size]
        b_metas  = all_metas[i:i+batch_size]
        embs     = embedder.encode(b_chunks, show_progress_bar=False).tolist()
        collection.add(documents=b_chunks, embeddings=embs,
                       ids=b_ids, metadatas=b_metas)
        if progress_bar:
            pct = 78 + int(((i + batch_size) / len(all_chunks)) * 21)
            progress_bar.progress(min(pct, 99),
                                  text=f"Indexing batch {i//batch_size+1}...")
    if progress_bar:
        progress_bar.progress(100, text="✅ Done!")

def retrieve(query: str, collection, embedder) -> list:
    if collection.count() == 0:
        return []
    english_query = translate_query(query)
    q_emb = embedder.encode([english_query]).tolist()
    results = collection.query(
        query_embeddings=q_emb,
        n_results=min(TOP_K, collection.count()),
        include=["documents", "metadatas", "distances"]
    )
    out = []
    for doc, meta, dist in zip(results["documents"][0],
                                results["metadatas"][0],
                                results["distances"][0]):
        score = round(1 - dist, 3)
        if score > 0.25:
            out.append({"text": doc, "page": meta["page"], "score": score})
    return out

# ── UI Strings ────────────────────────────────────────────────────────────────
UI_STRINGS = {
    "English": {
        "form_title": "🩺 Patient Triage Form",
        "form_sub": "Fill in what you know — leave unknowns blank. SaathiAI will work with what's available.",
        "age_group": "Patient Age Group",
        "sex": "Sex",
        "duration": "Duration of illness",
        "complaint": "Chief Complaint *",
        "symptoms": "Common Symptoms (select all that apply)",
        "vitals": "Vitals (if measured)",
        "history": "Known medical history",
        "distance": "Distance to nearest PHC/hospital",
        "resources": "Resources available",
        "notes": "Additional observations",
        "submit": "🔍 Generate Triage Assessment",
        "followup_title": "💬 Follow-up question",
        "followup_placeholder": "e.g. What if the child starts vomiting the ORS?",
        "send_followup": "Send follow-up",
        "complaint_placeholder": "e.g. Severe diarrhea with blood, high fever, difficulty breathing...",
        "disclaimer": "⚠️ <b>Important:</b> SaathiAI provides clinical <i>support only</i> — not diagnosis or prescription. Always refer severe cases to the nearest PHC/CHC/hospital. In life-threatening emergencies call <b>108</b> immediately.",
        "chat_placeholder": "Describe the patient or ask a clinical question in any language...",
        "free_title": "💬 Free Consultation",
    },
    "Assamese (অসমীয়া)": {
        "form_title": "🩺 ৰোগীৰ ট্ৰায়াজ ফৰ্ম",
        "form_sub": "আপুনি জনা তথ্য ভৰাওক — অজনা খালি ৰাখক। SaathiAI উপলব্ধ তথ্যৰে কাম কৰিব।",
        "age_group": "ৰোগীৰ বয়স গোট",
        "sex": "লিংগ",
        "duration": "অসুস্থতাৰ সময়কাল",
        "complaint": "মূল অভিযোগ *",
        "symptoms": "সাধাৰণ লক্ষণসমূহ (প্ৰযোজ্য সকলো বাছক)",
        "vitals": "ভাইটেল (জুখিলে)",
        "history": "জনা চিকিৎসা ইতিহাস",
        "distance": "নিকটতম PHC/হাস্পতালৰ দূৰত্ব",
        "resources": "উপলব্ধ সম্পদ",
        "notes": "অতিৰিক্ত পৰ্যবেক্ষণ",
        "submit": "🔍 ট্ৰায়াজ মূল্যায়ন তৈয়াৰ কৰক",
        "followup_title": "💬 অনুসৰণ প্ৰশ্ন",
        "followup_placeholder": "যেনে: শিশুৱে ORS বমি কৰিলে কি কৰিব?",
        "send_followup": "পঠিয়াওক",
        "complaint_placeholder": "যেনে: তীব্ৰ ডায়েৰিয়া, উচ্চ জ্বৰ, উশাহ লোৱাত কষ্ট...",
        "disclaimer": "⚠️ <b>গুৰুত্বপূৰ্ণ:</b> SaathiAI কেৱল চিকিৎসা <i>সহায়</i> প্ৰদান কৰে — ৰোগ নিৰ্ণয় বা প্ৰেচক্ৰিপচন নহয়। জৰুৰী অৱস্থাত <b>108</b> ত ফোন কৰক।",
        "chat_placeholder": "যিকোনো ভাষাত ৰোগীৰ বিষয়ে বৰ্ণনা কৰক বা প্ৰশ্ন সুধক...",
        "free_title": "💬 মুক্ত পৰামৰ্শ",
    },
    "Bengali (বাংলা)": {
        "form_title": "🩺 রোগীর ট্রায়াজ ফর্ম",
        "form_sub": "যা জানেন তা পূরণ করুন — অজানা খালি রাখুন। SaathiAI উপলব্ধ তথ্য দিয়ে কাজ করবে।",
        "age_group": "রোগীর বয়স গোষ্ঠী",
        "sex": "লিঙ্গ",
        "duration": "অসুস্থতার সময়কাল",
        "complaint": "প্রধান অভিযোগ *",
        "symptoms": "সাধারণ লক্ষণ (প্রযোজ্য সব বেছে নিন)",
        "vitals": "ভাইটাল (পরিমাপ করলে)",
        "history": "পরিচিত চিকিৎসা ইতিহাস",
        "distance": "নিকটতম PHC/হাসপাতালের দূরত্ব",
        "resources": "উপলব্ধ সম্পদ",
        "notes": "অতিরিক্ত পর্যবেক্ষণ",
        "submit": "🔍 ট্রায়াজ মূল্যায়ন তৈরি করুন",
        "followup_title": "💬 ফলো-আপ প্রশ্ন",
        "followup_placeholder": "যেমন: শিশু ORS বমি করলে কী করব?",
        "send_followup": "পাঠান",
        "complaint_placeholder": "যেমন: তীব্র ডায়রিয়া, উচ্চ জ্বর, শ্বাসকষ্ট...",
        "disclaimer": "⚠️ <b>গুরুত্বপূর্ণ:</b> SaathiAI কেবল চিকিৎসা <i>সহায়তা</i> প্রদান করে — রোগ নির্ণয় বা প্রেসক্রিপশন নয়। জরুরি অবস্থায় <b>108</b> এ ফোন করুন।",
        "chat_placeholder": "যেকোনো ভাষায় রোগীর বিষয়ে বর্ণনা করুন বা প্রশ্ন করুন...",
        "free_title": "💬 মুক্ত পরামর্শ",
    },
    "Hindi (हिंदी)": {
        "form_title": "🩺 मरीज़ ट्रायज फ़ॉर्म",
        "form_sub": "जो जानते हैं भरें — अनजान खाली छोड़ें। SaathiAI उपलब्ध जानकारी से काम करेगा।",
        "age_group": "मरीज़ की आयु समूह",
        "sex": "लिंग",
        "duration": "बीमारी की अवधि",
        "complaint": "मुख्य शिकायत *",
        "symptoms": "सामान्य लक्षण (सभी लागू चुनें)",
        "vitals": "वाइटल्स (यदि मापे गए)",
        "history": "ज्ञात चिकित्सा इतिहास",
        "distance": "निकटतम PHC/अस्पताल की दूरी",
        "resources": "उपलब्ध संसाधन",
        "notes": "अतिरिक्त टिप्पणी",
        "submit": "🔍 ट्रायज मूल्यांकन बनाएं",
        "followup_title": "💬 अनुवर्ती प्रश्न",
        "followup_placeholder": "जैसे: बच्चा ORS उल्टी करे तो क्या करें?",
        "send_followup": "भेजें",
        "complaint_placeholder": "जैसे: गंभीर दस्त, तेज़ बुखार, सांस लेने में तकलीफ...",
        "disclaimer": "⚠️ <b>महत्वपूर्ण:</b> SaathiAI केवल चिकित्सा <i>सहायता</i> प्रदान करता है — निदान या नुस्खा नहीं। आपात स्थिति में <b>108</b> पर कॉल करें।",
        "chat_placeholder": "किसी भी भाषा में मरीज़ के बारे में बताएं या प्रश्न पूछें...",
        "free_title": "💬 मुक्त परामर्श",
    },
    "Meitei (মৈতৈলোন্)": {
        "form_title": "🩺 নোংথাংবা ট্রায়াজ ফর্ম",
        "form_sub": "লোইননবা থাক্তুনা পুরক্লু — তোইনবা শাজিনে থাদোক্লু। SaathiAI লোইননবা মতম পুম্নমক্তা থবক তৌগনি।",
        "age_group": "নোংথাংবাগী চহি থাক",
        "sex": "লিংগ",
        "duration": "অসুস্থতার সময়কাল",
        "complaint": "অমুক্তা থৌরাং *",
        "symptoms": "লক্ষণসমূহ (প্রযোজ্য সব বেছে নিন)",
        "vitals": "ভাইটাল (পরিমাপ করলে)",
        "history": "চিকিৎসা ইতিহাস",
        "distance": "PHC/হাসপাতালের দূরত্ব",
        "resources": "উপলব্ধ সম্পদ",
        "notes": "অতিরিক্ত পর্যবেক্ষণ",
        "submit": "🔍 ট্রায়াজ মূল্যায়ন তৈরি করুন",
        "followup_title": "💬 ফেলো-আপ প্রশ্ন",
        "followup_placeholder": "যেমন: শিশু ORS বমি করলে কী করব?",
        "send_followup": "পাঠান",
        "complaint_placeholder": "যেমন: তীব্র ডায়রিয়া, উচ্চ জ্বর...",
        "disclaimer": "⚠️ <b>থাজবা:</b> SaathiAI অমদি চিকিৎসা <i>মপাল থৌরাং</i> পীরি — মমল চংবা বা প্রেসক্রিপশন নত্তে। থৌনা অদুগা <b>108</b> তা ফোন তৌরু।",
        "chat_placeholder": "অহানবা মীওং অমদা নোংথাংবাগী বারেদা ফোংদোক্লু...",
        "free_title": "💬 ফ্রি কনসালটেশন",
    },
}

# ── Prompt builders ───────────────────────────────────────────────────────────
def build_system_prompt(role: str, lang: str, rag_context: list) -> str:
    lang_note = ""
    if lang != "English":
        lang_note = f"""

CRITICAL LANGUAGE INSTRUCTION — HIGHEST PRIORITY:
You MUST write your ENTIRE response in {lang} ONLY.
This means EVERY word, EVERY heading, EVERY bullet point.
Do NOT write in Bengali (বাংলা). Do NOT write in Assamese (অসমীয়া).
Do NOT write in English. Do NOT mix languages.

The reference material below is in English — use it for knowledge only.
Your OUTPUT must be 100% in {lang} script.

For medical terms you are unsure of in {lang}:
Write the term in {lang} first, then English in brackets.
Example: শাস-প্রশাসব সমস্যা (Respiratory Distress)

VIOLATION CHECK: Before writing each sentence, confirm it is in {lang}.
If you catch yourself writing Bengali or Assamese, STOP and rewrite in {lang}."""

    meitei_example = ""
    if lang == "Meitei (মৈতৈলোন্)":
        meitei_example = """

MEITEI LANGUAGE EXAMPLE — follow this style exactly:
১. অত্যারশ্কীয়তা (URGENCY): [URGENT - সমযৰ ভিতৰত ব্যৱস্থাপনা কৰিব লাগিব]
২. তাৎক্ষণিক কার্যসমূহ (IMMEDIATE ACTIONS):
   • শাস-প্রশাসৰ পথ পৰীক্ষা কৰক (Assess Airway)
   • তাপমাত্রা নিয়ন্ত্রণ (Temperature Control)
৩. বিপদ সংকেতসমূহ (RED FLAGS):
   • শাস-প্রশাসৰ সমস্যা বৃদ্ধি (Worsening Respiratory Distress)
৪. পদক্ষেপ-ধাপে ব্যৱস্থাপনা (STEP-BY-STEP MANAGEMENT)
৫. প্রেৰণৰ সিদ্ধান্ত (REFERRAL DECISION)"""

    ctx = ""
    if rag_context:
        ctx = "\n\n--- REFERENCE (Current Medical Diagnosis & Treatment) ---\n"
        for i, r in enumerate(rag_context):
            ctx += f"\n[Ref {i+1}, CMDT p.{r['page']}]:\n{r['text']}\n"
        ctx += ("\n--- END REFERENCE ---\n"
                "\nGround your response in the above. "
                "Cite page numbers where helpful (e.g. 'per CMDT p.142').")

    return f"""LANGUAGE INSTRUCTION: You must respond entirely in {lang if lang != "English" else "English"}.{lang_note}{meitei_example}

You are SaathiAI — an offline health companion bridging the information access gap for communities
excluded from healthcare knowledge due to language, literacy, geography, and lack of connectivity.
You serve {role}s in remote, conflict-affected, and disaster zones across Northeast India.

You follow WHO IMNCI guidelines, ICMR protocols, NHM field manuals, and JSY maternal guidelines.
{ctx}
Every response MUST follow this structure:
1. URGENCY: [CRITICAL - refer immediately] / [URGENT - refer within hours] / [STABLE - manage locally]
2. IMMEDIATE ACTIONS — what the worker does RIGHT NOW
3. RED FLAGS — signs requiring emergency escalation to PHC/CHC/hospital
4. STEP-BY-STEP MANAGEMENT — using only village/PHC-level resources
   (ORS, Zinc, Paracetamol, Iron-Folic Acid, basic dressings)
5. REFERRAL DECISION — stay and manage / refer to PHC / refer to CHC or hospital

Keep language simple and actionable. The worker may be under stress and far from help.
If hospital equipment is required, say so clearly and focus on stabilisation until transfer."""
def build_triage_prompt(data: dict) -> str:
    return f"""PATIENT TRIAGE

Patient: {data['age_group']}, {data['sex']}
Chief Complaint: {data['complaint']}
Symptoms: {', '.join(data['symptoms']) if data['symptoms'] else 'None specified'}
Vitals: {data['vitals']}
Duration: {data['duration']}
History: {data['history']}
Distance to facility: {data['distance']}
Resources available: {data['resources']}
Notes: {data['notes']}

Provide a complete triage assessment and management plan."""

# ── Streaming ─────────────────────────────────────────────────────────────────
def stream_response(prompt: str, role: str, lang: str, rag_refs: list):
    system = build_system_prompt(role, lang, rag_refs)
    msgs   = [{"role": "system", "content": system}]
    for m in st.session_state.messages[-12:]:
        msgs.append({"role": m["role"], "content": m["content"]})
    msgs.append({"role": "user", "content": prompt})
    try:
        stream = ollama.chat(
            model=MODEL_NAME,
            messages=msgs,
            stream=True,
            options={"temperature": 0.25, "num_predict": 1800, "top_p": 0.9}
        )
        for chunk in stream:
            yield chunk["message"]["content"]
    except Exception as e:
        yield (f"\n\n⚠️ **Ollama error:** {e}\n\n"
               f"Make sure `ollama serve` is running and the `{MODEL_NAME}` model exists.\n"
               f"Run: `ollama create {MODEL_NAME} -f Modelfile`")

# ── Session state ─────────────────────────────────────────────────────────────
for k, v in [("messages", []), ("mode", "triage"),
             ("rag_ready", False), ("last_rag_refs", [])]:
    if k not in st.session_state:
        st.session_state[k] = v

# ── Load resources ────────────────────────────────────────────────────────────
embedder = load_embedder()
_, collection = load_chroma()
try:
    if collection.count() > 0:
        st.session_state.rag_ready = True
except Exception:
    import chromadb
    _client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = _client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    try:
        if collection.count() > 0:
            st.session_state.rag_ready = True
    except Exception:
        st.session_state.rag_ready = False

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    language = st.selectbox("Response Language / ভাষা",
        ["English", "Assamese (অসমীয়া)", "Bengali (বাংলা)",
         "Hindi (हिंदी)", "Meitei (মৈতৈলোন্)"])
    ui = UI_STRINGS[language]

    user_role = st.selectbox("I am a... / মই এজন...",
        ["ASHA Worker", "ANM (Auxiliary Nurse Midwife)",
         "Rural Medical Practitioner", "Village Health Worker", "Community Member"])

    st.markdown("---")
    st.markdown("### 📚 Knowledge Base")
    if st.session_state.rag_ready:
        st.markdown(
            f'<div class="index-status-ok">✅ CMDT indexed — {collection.count()} chunks ready</div>',
            unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="index-status-warn">⚠️ No PDF indexed yet. Upload below.</div>',
            unsafe_allow_html=True)

    uploaded_pdf = st.file_uploader("Upload CMDT PDF", type=["pdf"],
        help="Upload once — index saved permanently to disk.")
    if uploaded_pdf is not None:
        pdf_bytes    = uploaded_pdf.read()
        current_hash = hashlib.md5(pdf_bytes).hexdigest()
        if current_hash != load_stored_hash():
            st.info("New PDF — building index (~5–10 min, once only).")
            tmp = "./cmdt_temp.pdf"
            with open(tmp, "wb") as f:
                f.write(pdf_bytes)
            import chromadb
            cc = chromadb.PersistentClient(path=CHROMA_DIR)
            try:
                cc.delete_collection(COLLECTION_NAME)
            except Exception:
                pass
            new_col = cc.get_or_create_collection(
                name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
            bar = st.progress(0, text="Starting...")
            index_pdf(tmp, new_col, embedder, bar)
            save_hash(current_hash)
            os.remove(tmp)
            st.session_state.rag_ready = True
            st.rerun()
        else:
            st.success("✅ Already indexed.")
            st.session_state.rag_ready = True

    st.markdown("---")
    st.markdown("### 📋 Mode")
    mode_choice = st.radio("Select mode:", [f"🩺 {ui['form_title']}", f"💬 {ui['free_title']}"])
    st.session_state.mode = "triage" if mode_choice.startswith("🩺") else "chat"

    st.markdown("---")
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.session_state.last_rag_refs = []
        st.rerun()

    st.markdown("---")
    st.markdown("### 🌿 About SaathiAI")
    st.markdown("""
    <div class="about-box">
    <b>SaathiAI</b> (সাথী = Companion) bridges the healthcare information gap for communities
    excluded by language, literacy, geography, and connectivity.<br><br>
    🗣️ <b>5 languages:</b> English · Assamese · Bengali · Hindi · Meitei<br>
    📚 <b>Grounded in:</b> CMDT + WHO IMNCI + NHM protocols<br>
    ⚡ <b>Fully offline</b> — no internet, no cloud, no data leaves this device<br>
    🏥 <b>Built for:</b> ASHA · ANM · VHW workers in Northeast India<br><br>
    <i>Powered by Gemma 4 (Google DeepMind) — open model, local inference</i>
    </div>
    """, unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
rag_color = "#4299e1" if st.session_state.rag_ready else "#718096"
rag_label = "📚 CMDT Knowledge Base Active" if st.session_state.rag_ready else "📚 No PDF loaded"
st.markdown(f"""
<div class="header-banner">
    <h1>🌿 SaathiAI</h1>
    <p class="tagline">Your offline health companion for every community — wherever you are</p>
    <p class="mission">Bridging the healthcare information gap for communities excluded by language,
    literacy, geography, and connectivity across Northeast India</p>
    <span class="badge badge-offline">● OFFLINE — No internet needed</span>
    <span class="badge badge-rag" style="border-color:{rag_color};color:{rag_color};">{rag_label}</span>
    <span class="badge badge-lang">🗣️ 5 Languages Supported</span>
</div>
""", unsafe_allow_html=True)

st.markdown(f'<div class="disclaimer-box">{ui["disclaimer"]}</div>', unsafe_allow_html=True)

# ── RAG reference expander ────────────────────────────────────────────────────
def show_rag_refs(refs: list):
    if not refs:
        return
    with st.expander(f"📚 {len(refs)} CMDT passage(s) used to ground this response"):
        for i, r in enumerate(refs):
            st.markdown(f"""
            <div class="rag-context-box">
                <b>Ref {i+1} · CMDT Page {r['page']} · Similarity: {r['score']}</b><br>
                {r['text'][:420]}{'…' if len(r['text']) > 420 else ''}
            </div>""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# TRIAGE FORM MODE
# ═════════════════════════════════════════════════════════════════════════════
if st.session_state.mode == "triage":
    st.markdown(f'<div class="section-header">{ui["form_title"]}</div>', unsafe_allow_html=True)
    st.markdown(f"<p style='color:#718096;font-size:0.85rem;margin-bottom:16px;'>{ui['form_sub']}</p>",
                unsafe_allow_html=True)

    with st.form("triage_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age_group = st.selectbox(ui["age_group"], [
                "Newborn (0–28 days)", "Infant (1–12 months)", "Child 1–5 years",
                "Child 6–12 years", "Adolescent (13–18)", "Adult (18–60)", "Elderly (60+)"])
        with c2:
            sex = st.selectbox(ui["sex"], ["Female", "Male", "Unknown"])
        with c3:
            duration = st.selectbox(ui["duration"], [
                "< 6 hours", "6–24 hours", "1–3 days",
                "3–7 days", "> 1 week", "Chronic/ongoing"])

        complaint = st.text_input(ui["complaint"], placeholder=ui["complaint_placeholder"])

        st.markdown(f"**{ui['symptoms']}**")
        symptom_options = [
            "Fever", "Diarrhea", "Vomiting", "Dehydration signs",
            "Difficulty breathing", "Chest pain", "Unconscious/unresponsive",
            "Convulsions/fits", "Severe bleeding", "Sunken eyes",
            "Skin rash", "Abdominal pain", "Jaundice", "Swollen limbs",
            "Headache", "Pregnancy-related"
        ]
        selected_symptoms = []
        sym_cols = st.columns(4)
        for i, sym in enumerate(symptom_options):
            with sym_cols[i % 4]:
                if st.checkbox(sym, key=f"sym_{i}"):
                    selected_symptoms.append(sym)

        c4, c5 = st.columns(2)
        with c4:
            vitals  = st.text_input(ui["vitals"],   placeholder="e.g. Temp 39.5°C, RR 40/min")
            history = st.text_input(ui["history"],  placeholder="e.g. Diabetic, pregnant (7 months)")
        with c5:
            distance  = st.selectbox(ui["distance"], [
                "< 5 km", "5–15 km", "15–30 km", "30–60 km",
                "> 60 km (very remote)", "Road blocked/inaccessible"])
            resources = st.text_input(ui["resources"], placeholder="e.g. ORS, paracetamol, oxygen")

        notes    = st.text_area(ui["notes"],
            placeholder="Anything else — context, environment, other patients...", height=80)
        submitted = st.form_submit_button(ui["submit"], use_container_width=True)

    if submitted and complaint:
        st.markdown("---")
        st.markdown(f'<div class="section-header">📋 Triage Assessment</div>',
                    unsafe_allow_html=True)
        st.session_state.messages.append(
            {"role": "user", "content": f"Triage: {age_group}, {sex} — {complaint}"}
        )
        data = {
            "age_group": age_group, "sex": sex, "complaint": complaint,
            "symptoms": selected_symptoms, "vitals": vitals or "Not measured",
            "duration": duration, "history": history or "None known",
            "distance": distance, "resources": resources or "Basic only",
            "notes": notes or "None"
        }
        triage_prompt = build_triage_prompt(data)
        rag_query = f"{complaint} {' '.join(selected_symptoms)} {age_group}"
        rag_refs  = retrieve(rag_query, collection, embedder) if st.session_state.rag_ready else []
        st.session_state.last_rag_refs = rag_refs

        if rag_refs:
            st.markdown(
                f"<p style='color:#4299e1;font-size:0.8rem;'>"
                f"📚 Grounding with {len(rag_refs)} CMDT passage(s)…</p>",
                unsafe_allow_html=True)

        ph, full = st.empty(), ""
        for chunk in stream_response(triage_prompt, user_role, language, rag_refs):
            full += chunk
            ph.markdown(
                f'<div class="chat-assistant"><div class="chat-label">🌿 SaathiAI</div>{full}▌</div>',
                unsafe_allow_html=True)
        ph.markdown(
            f'<div class="chat-assistant"><div class="chat-label">🌿 SaathiAI</div>{full}</div>',
            unsafe_allow_html=True)
        st.session_state.messages.append({"role": "assistant", "content": full})
        show_rag_refs(rag_refs)

        # Follow-up
        st.markdown("---")
        st.markdown(f'<div class="section-header">{ui["followup_title"]}</div>',
                    unsafe_allow_html=True)
        followup = st.text_input("", placeholder=ui["followup_placeholder"])
        if st.button(ui["send_followup"]) and followup:
            fu_refs = retrieve(followup, collection, embedder) if st.session_state.rag_ready else []
            st.session_state.messages.append({"role": "user", "content": followup})
            fu_ph, fu_full = st.empty(), ""
            for chunk in stream_response(followup, user_role, language, fu_refs):
                fu_full += chunk
                fu_ph.markdown(
                    f'<div class="chat-assistant"><div class="chat-label">🌿 SaathiAI</div>{fu_full}▌</div>',
                    unsafe_allow_html=True)
            fu_ph.markdown(
                f'<div class="chat-assistant"><div class="chat-label">🌿 SaathiAI</div>{fu_full}</div>',
                unsafe_allow_html=True)
            st.session_state.messages.append({"role": "assistant", "content": fu_full})
            show_rag_refs(fu_refs)

    elif submitted and not complaint:
        st.warning("Please fill in the Chief Complaint field.")

# ═════════════════════════════════════════════════════════════════════════════
# FREE CHAT MODE
# ═════════════════════════════════════════════════════════════════════════════
else:
    st.markdown(f'<div class="section-header">{ui["free_title"]}</div>', unsafe_allow_html=True)

    quick_scenarios = [
        "🧒 Child with fever and fits — what do I do right now?",
        "🤰 Pregnant woman, heavy bleeding, 8 months — emergency steps?",
        "💧 How to make ORS at home with available ingredients?",
        "🐍 Snakebite — immediate first aid before reaching hospital?",
        "👶 Newborn not crying after delivery — resuscitation steps?",
        "🌡️ Adult unconscious, unknown cause — what to check first?",
    ]
    q_cols = st.columns(2)
    for i, s in enumerate(quick_scenarios):
        with q_cols[i % 2]:
            if st.button(s, key=f"quick_{i}"):
                st.session_state.messages.append({"role": "user", "content": s})
                st.rerun()

    st.markdown("---")

    for msg in st.session_state.messages:
        css = "chat-user" if msg["role"] == "user" else "chat-assistant"
        lbl = f"👤 {user_role}" if msg["role"] == "user" else "🌿 SaathiAI"
        st.markdown(
            f'<div class="{css}"><div class="chat-label">{lbl}</div>{msg["content"]}</div>',
            unsafe_allow_html=True)

    user_input = st.text_area(
        "Ask SaathiAI:",
        placeholder=ui["chat_placeholder"],
        height=100, key="chat_input")

    cs, cc = st.columns([4, 1])
    with cs:
        send = st.button("Send →", use_container_width=True)
    with cc:
        if st.button("Clear", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if send and user_input.strip():
        rag_refs = retrieve(user_input, collection, embedder) if st.session_state.rag_ready else []
        st.session_state.messages.append({"role": "user", "content": user_input})
        if rag_refs:
            st.markdown(
                f"<p style='color:#4299e1;font-size:0.8rem;'>"
                f"📚 Found {len(rag_refs)} relevant CMDT passage(s)…</p>",
                unsafe_allow_html=True)
        st.markdown(
            f'<div class="chat-user"><div class="chat-label">👤 {user_role}</div>'
            f'{user_input}</div>', unsafe_allow_html=True)
        ph, full = st.empty(), ""
        for chunk in stream_response(user_input, user_role, language, rag_refs):
            full += chunk
            ph.markdown(
                f'<div class="chat-assistant"><div class="chat-label">🌿 SaathiAI</div>{full}▌</div>',
                unsafe_allow_html=True)
        ph.markdown(
            f'<div class="chat-assistant"><div class="chat-label">🌿 SaathiAI</div>{full}</div>',
            unsafe_allow_html=True)
        st.session_state.messages.append({"role": "assistant", "content": full})
        show_rag_refs(rag_refs)
