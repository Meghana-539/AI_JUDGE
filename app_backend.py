"""
================================================================
AI JUDGE — Flask Backend API (with Party Name Detection + SHAP XAI)
================================================================
Run:   python app_backend.py
Open:  http://127.0.0.1:5000
================================================================
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pickle, re, os, numpy as np
import torch, torch.nn.functional as F
from tokenizers import ByteLevelBPETokenizer
from mini_gpt import MiniGPT
from decision_tree       import DecisionTree, DecisionNode
from logistic_regression import LogisticRegression, TFIDFVectorizer
from explainability      import explain_case, explanation_to_api_response

app = Flask(__name__)
from flask_cors import CORS

CORS(app)
@app.before_request
def handle_options():
    if request.method == "OPTIONS":
        return "", 200
@app.after_request
def add_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response
# ── Load models ───────────────────────────────────────────────────────────
print("[→] Loading models...")
with open("decision_tree.pkl", "rb") as f:
    dt_model = pickle.load(f)
print("[✓] Decision Tree loaded")

with open("logistic_regression.pkl", "rb") as f:
    bundle = pickle.load(f)
lr_model   = bundle["model"]
vectorizer = bundle["vectorizer"]
print("[✓] Logistic Regression loaded")

tokenizer = ByteLevelBPETokenizer("tokenizer/vocab.json", "tokenizer/merges.txt")
llm = MiniGPT(5000)
llm.load_state_dict(torch.load("legal_llm.pt", map_location="cpu"))
llm.eval()
print("[✓] LLM loaded")

# ── Build SHAP background from training data (done once at startup) ────────
_background_X     = None
_background_texts = None

def _load_shap_background():
    global _background_X, _background_texts
    try:
        import json
        from decision_tree import extract_features as _ef
        with open("train_data.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        texts             = [item.get("text", "") for item in data]
        _background_X     = np.array([_ef(t) for t in texts], dtype=np.float32)
        _background_texts = texts
        print(f"[✓] SHAP background loaded — {len(texts)} training samples")
    except Exception as e:
        print(f"[!] SHAP background not loaded (train_data.json missing?): {e}")
        print("[→] SHAP will use synthetic background — still works fine")

_load_shap_background()
print("[✓] All models ready!\n")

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


# ── Party name extractor ──────────────────────────────────────────────────
def extract_parties(text):
    appellant  = None
    respondent = None
    m = re.search(r'([A-Z][A-Z\s\.\,]{3,60}?)\s*[\.]{2,}\s*(?:APPELLANT|PETITIONER)', text)
    if m: appellant = m.group(1).strip().title()
    m = re.search(r'([A-Z][A-Z\s\.\,]{3,60}?)\s*[\.]{2,}\s*RESPONDENT', text)
    if m: respondent = m.group(1).strip().title()
    m = re.search(r'([A-Z][A-Za-z\s\.]{3,50})\s+(?:VERSUS|VS\.?|V\.)\s+([A-Z][A-Za-z\s\.]{3,50})', text)
    if m:
        if not appellant:  appellant  = m.group(1).strip().title()
        if not respondent: respondent = m.group(2).strip().title()
    m = re.search(r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,4})\s+vs\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,4})', text)
    if m:
        if not appellant:  appellant  = m.group(1).strip()
        if not respondent: respondent = m.group(2).strip()
    m = re.search(r'([A-Z][A-Za-z\s\.]{3,50})\s*\(Petitioner', text)
    if m and not appellant: appellant = m.group(1).strip()
    m = re.search(r'([A-Z][A-Za-z\s\.]{3,50})\s*\(Respondent', text)
    if m and not respondent: respondent = m.group(1).strip()
    if not appellant:
        m = re.search(r'(State\s+of\s+[A-Za-z]+)', text, re.IGNORECASE)
        if m: appellant = m.group(1).strip().title()
    if not appellant:
        m = re.search(r'(?:appellant|petitioner)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})', text, re.IGNORECASE)
        if m: appellant = m.group(1).strip()
    if not respondent:
        m = re.search(r'(?:respondent|accused)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})', text, re.IGNORECASE)
        if m: respondent = m.group(1).strip()

    def clean(name):
        if not name: return None
        name = re.sub(r'\s+', ' ', name).strip()
        name = re.sub(r'\s*(through|by|rep\.|represented|&).*$', '', name, flags=re.IGNORECASE)
        name = name.strip('.,- ').strip()[:60]
        return name if len(name) > 2 else None

    return (
        clean(appellant)  or "Petitioner / Appellant",
        clean(respondent) or "Respondent / Accused"
    )


# ── LLM generation ────────────────────────────────────────────────────────
def generate_reasoning(prompt, max_new_tokens=80):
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


# ── Core prediction logic ─────────────────────────────────────────────────
def run_prediction(text):
    tl = text.lower()
    petitioner, respondent = extract_parties(text)
    X_feat   = extract_features(text)
    dt_label = int(dt_model.predict(X_feat)[0])
    dt_proba = dt_model.predict_proba(X_feat)[0].tolist()
    X_tfidf  = vectorizer.transform([text])
    lr_label = int(lr_model.predict(X_tfidf)[0])
    lr_proba = lr_model.predict_proba(X_tfidf)[0].tolist()
    ens_proba   = [0.4*dt_proba[i] + 0.6*lr_proba[i] for i in range(2)]
    final_label = 1 if ens_proba[1] >= 0.5 else 0
    confidence  = round(ens_proba[final_label] * 100, 1)
    if final_label == 1:
        winner = petitioner; loser = respondent; party_msg = f"{winner} WINS"
    else:
        winner = respondent; loser = petitioner; party_msg = f"{winner} WINS"
    prompt = (
        f"The court held that {petitioner} succeeded and the accused {respondent} was convicted. The prosecution proved its case beyond reasonable doubt."
        if final_label == 1 else
        f"The court held that {respondent} succeeded and was acquitted. The prosecution failed to prove the case beyond reasonable doubt."
    )
    reasoning = generate_reasoning(prompt)
    charges  = [c for c in CHARGE_SEVERITY if c in tl]
    sections = list(set(re.findall(r'section\s+\d+[a-z]?', tl)))
    evi_kw   = ["forensic","dna","witness","cctv","fingerprint","confession","fir","postmortem"]
    evidence = [e for e in evi_kw if e in tl]
    return {
        "label":       final_label,
        "verdict":     "CONVICTED / APPEAL UPHELD" if final_label==1 else "ACQUITTED / APPEAL DISMISSED",
        "winner":      winner,
        "loser":       loser,
        "party_msg":   party_msg,
        "petitioner":  petitioner,
        "respondent":  respondent,
        "confidence":  confidence,
        "dt":  { "label": dt_label, "proba": [round(p*100,1) for p in dt_proba], "confidence": round(dt_proba[dt_label]*100,1) },
        "lr":  { "label": lr_label, "proba": [round(p*100,1) for p in lr_proba], "confidence": round(lr_proba[lr_label]*100,1) },
        "ens": { "proba": [round(p*100,1) for p in ens_proba] },
        "reasoning": reasoning,
        "stats": {
            "words":    len(text.split()),
            "charges":  charges,
            "sections": [s.upper() for s in sections[:6]],
            "evidence": evidence,
        }
    }


# ── Routes ────────────────────────────────────────────────────────────────
@app.route('/')
def homepage():
    return send_from_directory('.', 'index.html')

@app.route('/predict', methods=['POST', 'OPTIONS'])
def predict():
    if request.method == 'OPTIONS':
        return jsonify({}), 200
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({"error": "Missing 'text' field"}), 400
    text = data['text'].strip()
    if len(text.split()) < 5:
        return jsonify({"error": "Text too short"}), 400
    try:
        return jsonify(run_prediction(text))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/predict-pdf', methods=['POST', 'OPTIONS'])
def predict_pdf():
    if request.method == 'OPTIONS':
        return jsonify({}), 200
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files['file']
    try:
        import pdfplumber, io
        text = ""
        with pdfplumber.open(io.BytesIO(file.read())) as pdf:
            for page in pdf.pages:
                pt = page.extract_text()
                if pt: text += pt + "\n"
        text = text.strip()
        if not text:
            return jsonify({"error": "Could not extract text from PDF"}), 400
        result = run_prediction(text)
        result['extracted_words'] = len(text.split())
        result['_text'] = text   # echo for frontend SHAP call
        return jsonify(result)
    except ImportError:
        return jsonify({"error": "Run: pip install pdfplumber"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── NEW: SHAP Explain endpoint ─────────────────────────────────────────────
@app.route('/explain', methods=['POST', 'OPTIONS'])
def explain():
    if request.method == 'OPTIONS':
        return jsonify({}), 200
    """
    POST /explain
    Body: { "text": "...court case text..." }
          OR send as part of /predict-pdf flow by passing extracted text

    Returns SHAP explanation JSON:
    {
        "verdict":      "CONVICTED / APPEAL UPHELD",
        "confidence":   88.0,
        "base_value":   68.1,
        "top_features": [ { "name": ..., "value": ..., "shap": ..., "direction": ... } ],
        "top_words":    { "convict": [...], "acquit": [...] },
        "summary":      "The verdict is primarily driven by ..."
    }
    """
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({"error": "Missing 'text' field"}), 400

    text = data['text'].strip()
    if len(text.split()) < 5:
        return jsonify({"error": "Text too short"}), 400

    try:
        # Get ensemble prediction first
        result = run_prediction(text)

        # Run SHAP explanation
        exp = explain_case(
            text, dt_model, lr_model, vectorizer,
            verdict          = result["verdict"],
            confidence       = result["confidence"],
            background_X     = _background_X,
            background_texts = _background_texts,
        )

        api_resp = explanation_to_api_response(exp, result["verdict"], result["confidence"])

        # Also include full prediction result so frontend can update both panels
        api_resp["prediction"] = result

        return jsonify(api_resp)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/explain-pdf', methods=['POST', 'OPTIONS'])
def explain_pdf():
    """Same as /explain but accepts a PDF file upload."""
    if request.method == 'OPTIONS':
        return jsonify({}), 200
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files['file']
    try:
        import pdfplumber, io
        text = ""
        with pdfplumber.open(io.BytesIO(file.read())) as pdf:
            for page in pdf.pages:
                pt = page.extract_text()
                if pt: text += pt + "\n"
        text = text.strip()
        if not text:
            return jsonify({"error": "Could not extract text from PDF"}), 400

        result = run_prediction(text)
        exp    = explain_case(
            text, dt_model, lr_model, vectorizer,
            verdict          = result["verdict"],
            confidence       = result["confidence"],
            background_X     = _background_X,
            background_texts = _background_texts,
        )
        api_resp = explanation_to_api_response(exp, result["verdict"], result["confidence"])
        api_resp["prediction"]       = result
        api_resp["extracted_words"]  = len(text.split())
        return jsonify(api_resp)

    except ImportError:
        return jsonify({"error": "Run: pip install pdfplumber"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/health')
def health():
    return jsonify({"status": "ok", "models": ["decision_tree", "logistic_regression", "llm"], "xai": "shap_enabled"})


if __name__ == '__main__':
    print("=" * 55)
    print("  AI JUDGE — Flask Backend")
    print("=" * 55)
    print("  Open: http://127.0.0.1:5000")
    print("  XAI:  POST /explain  or  POST /explain-pdf")
    print("=" * 55 + "\n")
    app.run(debug=False, port=5000, host='0.0.0.0')