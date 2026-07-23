"""
================================================================
AI JUDGE — PHASE 6: STREAMLIT UI (with PDF support)
================================================================
Run: streamlit run app.py
================================================================
"""

import streamlit as st
import pickle, re, numpy as np
import torch, torch.nn.functional as F
from tokenizers import ByteLevelBPETokenizer
from mini_gpt import MiniGPT
from decision_tree       import DecisionTree, DecisionNode
from logistic_regression import LogisticRegression, TFIDFVectorizer

# ── Page config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI-Assisted Judge",
    page_icon="⚖️",
    layout="wide"
)

st.markdown("""
<style>
.verdict-convicted {
    background: linear-gradient(135deg, #fee2e2, #fecaca);
    border-left: 8px solid #dc2626;
    padding: 20px 25px; border-radius: 12px;
    font-size: 22px; font-weight: bold; color: #7f1d1d;
    margin: 15px 0;
}
.verdict-acquitted {
    background: linear-gradient(135deg, #dcfce7, #bbf7d0);
    border-left: 8px solid #16a34a;
    padding: 20px 25px; border-radius: 12px;
    font-size: 22px; font-weight: bold; color: #14532d;
    margin: 15px 0;
}
.reasoning-box {
    background: #eff6ff;
    border-left: 6px solid #2563eb;
    padding: 18px 20px; border-radius: 10px;
    color: #1e3a5f; font-size: 15px; line-height: 1.7;
    margin: 10px 0;
}
.section-header {
    font-size: 18px; font-weight: bold;
    color: #1e3a5f; margin: 20px 0 8px 0;
}
</style>
""", unsafe_allow_html=True)


# ── PDF Reader ────────────────────────────────────────────────────────────

def read_pdf(file_bytes):
    """Extract text from PDF bytes using pdfplumber."""
    try:
        import pdfplumber, io
        text = ""
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text.strip()
    except ImportError:
        # Fallback: try PyPDF2
        try:
            import PyPDF2, io
            reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
            text   = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
            return text.strip()
        except ImportError:
            return None
    except Exception as e:
        return None


# ── Feature extractor ─────────────────────────────────────────────────────

CHARGE_SEVERITY = {
    "murder":10,"rape":10,"terrorism":10,"attempt to murder":9,
    "kidnapping":8,"dacoity":8,"drug trafficking":8,"robbery":7,
    "corruption":7,"extortion":7,"money laundering":7,"fraud":6,
    "bribery":6,"embezzlement":6,"assault":5,"cheating":5,
    "forgery":5,"theft":4,"defamation":3,
}

def extract_features(text):
    tl = text.lower(); words = tl.split()
    charges  = [c for c in CHARGE_SEVERITY if c in tl]
    scores   = [CHARGE_SEVERITY[c] for c in charges]
    evi_kw   = ["forensic","witness","testimony","cctv","dna","fingerprint",
                "confession","documentary","exhibit","affidavit","fir",
                "postmortem","report","certificate"]
    evidence = [e for e in evi_kw if e in tl]
    sections = re.findall(r'section\s+\d+[a-z]?', tl)
    court    = 3 if "supreme court" in tl else 2 if "high court" in tl else \
               1 if "sessions" in tl else 0
    ctype    = 0 if any(k in tl for k in ["ipc","crpc","fir","murder","rape","accused"]) else \
               2 if any(k in tl for k in ["constitution","fundamental right","writ"]) else \
               3 if any(k in tl for k in ["divorce","custody","matrimonial"]) else 1
    return np.array([[
        len(charges), max(scores) if scores else 0,
        float(np.mean(scores)) if scores else 0.0, len(evidence),
        int("forensic" in evidence or "dna" in evidence),
        int("witness"  in evidence or "testimony" in evidence),
        int("confession" in evidence),
        int("exhibit"  in evidence or "documentary" in evidence),
        len(sections),
        int(bool(re.search(r'\bipc\b|indian penal code', tl))),
        int(bool(re.search(r'\bcrpc\b|criminal procedure', tl))),
        court, ctype, len(words),
        len(re.findall(r'\b(?:prosecution|complainant|state)\b', tl)),
        len(re.findall(r'\b(?:defence|defense|accused|defendant)\b', tl)),
        len(re.findall(r'\b(?:appeal|appellant|revision)\b', tl)),
        int(bool(re.search(r'\b(?:convicted|guilty|sentenced|liable)\b', tl))),
        int(bool(re.search(r'\b(?:acquitted|not guilty|innocent|discharged)\b', tl))),
    ]], dtype=np.float32)


# ── Load models ───────────────────────────────────────────────────────────

@st.cache_resource
def load_models():
    with open("decision_tree.pkl", "rb") as f:
        dt = pickle.load(f)
    with open("logistic_regression.pkl", "rb") as f:
        bundle = pickle.load(f)
    tok = ByteLevelBPETokenizer(
        "tokenizer/vocab.json", "tokenizer/merges.txt"
    )
    llm = MiniGPT(5000)
    llm.load_state_dict(torch.load("legal_llm.pt", map_location="cpu"))
    llm.eval()
    return dt, bundle["model"], bundle["vectorizer"], tok, llm


# ── LLM generation ────────────────────────────────────────────────────────

def generate_reasoning(llm, tokenizer, prompt, max_new_tokens=80):
    VOCAB_SIZE = 5000; MAX_LEN = 128
    PAD_ID = tokenizer.token_to_id("<pad>") or 0
    EOS_ID = tokenizer.token_to_id("<eos>") or 2
    BOS_ID = tokenizer.token_to_id("<bos>") or 1
    STOP   = {PAD_ID, EOS_ID}
    ids    = [min(i, VOCAB_SIZE-1) for i in tokenizer.encode(prompt).ids][:MAX_LEN-max_new_tokens-1]
    input_ids = torch.tensor([ids])
    with torch.no_grad():
        for _ in range(max_new_tokens):
            ctx    = input_ids[:, -(MAX_LEN-1):]
            logits = llm(ctx)[0, -1, :].clone() / 0.8
            logits[PAD_ID] = logits[BOS_ID] = float('-inf')
            for tid in set(input_ids[0].tolist()[-60:]):
                if 0 <= tid < VOCAB_SIZE:
                    logits[tid] = logits[tid]/1.3 if logits[tid]>0 else logits[tid]*1.3
            vals, _ = torch.topk(logits, min(40, VOCAB_SIZE))
            logits[logits < vals[-1]] = float('-inf')
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1).unsqueeze(0)
            if nxt.item() in STOP: break
            input_ids = torch.cat([input_ids, nxt], dim=1)
    text = tokenizer.decode(input_ids[0].tolist())
    for t in ["<pad>","<bos>","<eos>"]: text = text.replace(t, "")
    return " ".join(text.split())


# ── Ensemble ──────────────────────────────────────────────────────────────

def judge(text, dt, lr, vec, tok, llm):
    X_feat   = extract_features(text)
    dt_label = int(dt.predict(X_feat)[0])
    dt_proba = dt.predict_proba(X_feat)[0]

    X_tfidf  = vec.transform([text])
    lr_label = int(lr.predict(X_tfidf)[0])
    lr_proba = lr.predict_proba(X_tfidf)[0]

    ens_proba   = 0.4 * dt_proba + 0.6 * lr_proba
    final_label = int(ens_proba[1] >= 0.5)
    confidence  = ens_proba[final_label] * 100

    prompt = ("The court held that the accused was convicted. The prosecution proved its case beyond reasonable doubt."
              if final_label == 1 else
              "The court held that the accused was acquitted. The prosecution failed to prove the case beyond reasonable doubt.")
    reasoning = generate_reasoning(llm, tok, prompt)

    return {
        "label":      final_label,
        "verdict":    "CONVICTED / APPEAL UPHELD"    if final_label == 1 else "ACQUITTED / APPEAL DISMISSED",
        "party":      "🏛️ Prosecution / State wins"  if final_label == 1 else "🧑 Defense / Accused wins",
        "confidence": round(confidence, 1),
        "dt_conf":    round(dt_proba[dt_label] * 100, 1),
        "lr_conf":    round(lr_proba[lr_label] * 100, 1),
        "dt_proba":   dt_proba.tolist(),
        "lr_proba":   lr_proba.tolist(),
        "reasoning":  reasoning,
    }


# ── UI ────────────────────────────────────────────────────────────────────

st.title("⚖️ AI-Assisted Judge")
st.markdown("*Upload a court case document (PDF or TXT) or paste the case facts to get an instant AI verdict.*")
st.divider()

# Load models
with st.spinner("Loading AI models..."):
    dt, lr, vec, tok, llm = load_models()
st.success("✅ All models ready — Decision Tree | Logistic Regression | LLM")
st.divider()

# ── Input section ─────────────────────────────────────────────────────────
col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("📂 Upload Court Document")

    input_method = st.radio(
        "Choose input method:",
        ["📄 Upload PDF", "📝 Upload TXT", "✏️ Paste text manually"],
        horizontal=True
    )

    case_text = ""

    if input_method == "📄 Upload PDF":
        uploaded = st.file_uploader(
            "Upload court judgment PDF", type=["pdf"],
            help="Upload any Indian court judgment in PDF format"
        )
        if uploaded:
            with st.spinner("Reading PDF..."):
                file_bytes = uploaded.read()
                case_text  = read_pdf(file_bytes)

            if case_text:
                st.success(f"✅ PDF read successfully — {len(case_text.split())} words extracted")
                with st.expander("📄 View extracted text"):
                    st.text_area("Extracted text:", case_text[:2000] + ("..." if len(case_text)>2000 else ""), height=200)
            else:
                st.error("❌ Could not read PDF. Install pdfplumber: pip install pdfplumber")
                st.code("pip install pdfplumber")

    elif input_method == "📝 Upload TXT":
        uploaded = st.file_uploader(
            "Upload court case text file", type=["txt"]
        )
        if uploaded:
            case_text = uploaded.read().decode("utf-8", errors="ignore")
            st.success(f"✅ File read — {len(case_text.split())} words")
            with st.expander("📄 View file contents"):
                st.text_area("Contents:", case_text[:2000], height=200)

    else:
        case_text = st.text_area(
            "Paste case facts:",
            height=220,
            placeholder="Example:\nThe accused was charged under Section 302 IPC for the murder of the deceased. The prosecution presented DNA forensic evidence and consistent eyewitness testimony. The High Court upheld the conviction and sentenced the accused to life imprisonment..."
        )

with col_right:
    st.subheader("📋 Quick Sample Cases")
    st.markdown("Click to auto-fill:")

    if st.button("🔴 Murder Conviction", use_container_width=True):
        st.session_state["auto_text"] = "The accused was charged under Section 302 IPC for murder. The DNA forensic evidence confirmed the guilt of the accused. The eyewitness testimony was consistent and corroborated by medical evidence. The High Court upheld the conviction and sentenced the accused to life imprisonment."

    if st.button("🟢 Acquittal Case", use_container_width=True):
        st.session_state["auto_text"] = "The accused was acquitted by the Sessions Court. The prosecution failed to prove the case beyond reasonable doubt. The eyewitness testimony was contradictory and unreliable. No forensic evidence was produced before the court."

    if st.button("🔴 Rape Conviction", use_container_width=True):
        st.session_state["auto_text"] = "The accused was convicted under Section 376 IPC for rape. The victim testimony was consistent and reliable. The DNA report matched the accused. The court sentenced the accused to ten years rigorous imprisonment."

    if st.button("🔴 Fraud Case", use_container_width=True):
        st.session_state["auto_text"] = "The accused was convicted under Section 420 IPC for cheating investors by making false promises. The prosecution proved the accused misappropriated crores of rupees. The conviction was upheld by the High Court."

    if "auto_text" in st.session_state:
        case_text = st.session_state["auto_text"]
        st.info("✅ Sample loaded — click Analyze!")

st.divider()

# ── Analyze button ────────────────────────────────────────────────────────
analyze = st.button("⚖️ ANALYZE CASE", type="primary", use_container_width=True)

if analyze:
    if not case_text or not case_text.strip():
        st.warning("⚠️ Please upload a file or paste case text first.")
    elif len(case_text.split()) < 10:
        st.warning("⚠️ Please provide more case details (at least 10 words).")
    else:
        with st.spinner("🤖 Analyzing with Decision Tree + Logistic Regression + LLM..."):
            result = judge(case_text, dt, lr, vec, tok, llm)

        st.divider()
        st.subheader("📊 Analysis Results")

        # ── Verdict banner ────────────────────────────────────────
        css = "verdict-convicted" if result["label"] == 1 else "verdict-acquitted"
        icon = "🔴" if result["label"] == 1 else "🟢"
        st.markdown(f"""
        <div class="{css}">
            {icon} &nbsp; {result['verdict']}
            <br>
            <span style="font-size:16px; font-weight:normal;">
                {result['party']} &nbsp;|&nbsp; Overall Confidence: {result['confidence']}%
            </span>
        </div>
        """, unsafe_allow_html=True)

        # ── Model metrics ─────────────────────────────────────────
        st.markdown('<div class="section-header">🤖 Model Confidence Breakdown</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("🌳 Decision Tree",       f"{result['dt_conf']}%",  help="Based on 19 legal features")
        c2.metric("📊 Logistic Regression",  f"{result['lr_conf']}%",  help="Based on TF-IDF text features")
        c3.metric("⚖️ Ensemble (Final)",     f"{result['confidence']}%", help="DT 40% + LR 60% weighted")

        # ── Probability bars ──────────────────────────────────────
        st.markdown('<div class="section-header">📈 Verdict Probabilities</div>', unsafe_allow_html=True)
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Decision Tree**")
            st.progress(result["dt_proba"][0], text=f"Acquitted: {result['dt_proba'][0]*100:.1f}%")
            st.progress(result["dt_proba"][1], text=f"Convicted: {result['dt_proba'][1]*100:.1f}%")
        with col_b:
            st.markdown("**Logistic Regression**")
            st.progress(result["lr_proba"][0], text=f"Acquitted: {result['lr_proba'][0]*100:.1f}%")
            st.progress(result["lr_proba"][1], text=f"Convicted: {result['lr_proba'][1]*100:.1f}%")

        # ── LLM Reasoning ─────────────────────────────────────────
        st.markdown('<div class="section-header">📝 AI-Generated Legal Reasoning</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="reasoning-box">{result["reasoning"]}</div>', unsafe_allow_html=True)

        # ── Case stats ────────────────────────────────────────────
        st.markdown('<div class="section-header">📋 Case Statistics</div>', unsafe_allow_html=True)
        tl = case_text.lower()
        charges  = [c for c in CHARGE_SEVERITY if c in tl]
        sections = re.findall(r'section\s+\d+[a-z]?', tl)
        evi_kw   = ["forensic","dna","witness","cctv","fingerprint","confession","fir"]
        evidence = [e for e in evi_kw if e in tl]

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("📄 Word Count",     len(case_text.split()))
        s2.metric("⚖️ Charges Found",  len(charges))
        s3.metric("📖 Sections Cited", len(sections))
        s4.metric("🔬 Evidence Types", len(evidence))

        if charges:
            st.markdown(f"**Charges detected:** {', '.join(charges)}")
        if sections:
            st.markdown(f"**Sections cited:** {', '.join(sections[:5])}")

        st.divider()
        st.caption("⚠️ This AI system is for educational/research purposes only and does not constitute legal advice.")

# ── Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚖️ AI Judge")
    st.markdown("""
    **Three AI models work together:**

    🌳 **Decision Tree**
    Built from scratch (NumPy)
    Uses 19 legal features extracted
    from the case text.

    📊 **Logistic Regression**
    Built from scratch (NumPy)
    Uses TF-IDF text features
    with gradient descent.

    🤖 **LLM (MiniGPT)**
    Causal transformer built
    from scratch (PyTorch).
    Trained on Indian legal corpus.

    ---
    **Ensemble formula:**
    `DT(40%) + LR(60%)`

    ---
    **PDF Support:**
    Install pdfplumber for PDF:
    ```
    pip install pdfplumber
    ```
    """)

    st.divider()
    st.markdown("**Supported formats:**")
    st.markdown("📄 PDF court judgments")
    st.markdown("📝 TXT case files")
    st.markdown("✏️ Pasted text")