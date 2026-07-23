"""
================================================================
AI JUDGE — PHASE 5: ENSEMBLE
================================================================
Combines Decision Tree + Logistic Regression + LLM
Output: WHO WON + CONFIDENCE % + WHY (reasoning)
================================================================
"""

import pickle, re, numpy as np
import torch, torch.nn.functional as F
from tokenizers import ByteLevelBPETokenizer
from mini_gpt import MiniGPT

# CRITICAL: import classes so pickle can deserialize .pkl files
from decision_tree        import DecisionTree, DecisionNode
from logistic_regression  import LogisticRegression, TFIDFVectorizer

# ── Feature extractor ────────────────────────────────────────────────────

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


# ── Load all models ───────────────────────────────────────────────────────

def load_all_models():
    print("[→] Loading Decision Tree...")
    with open("decision_tree.pkl", "rb") as f:
        dt_model = pickle.load(f)
    print("[✓] Decision Tree loaded")

    print("[→] Loading Logistic Regression...")
    with open("logistic_regression.pkl", "rb") as f:
        bundle = pickle.load(f)
    lr_model   = bundle["model"]
    vectorizer = bundle["vectorizer"]
    print("[✓] Logistic Regression loaded")

    print("[→] Loading LLM...")
    tokenizer = ByteLevelBPETokenizer(
        "tokenizer/vocab.json", "tokenizer/merges.txt"
    )
    llm = MiniGPT(5000)
    llm.load_state_dict(torch.load("legal_llm.pt", map_location="cpu"))
    llm.eval()
    print("[✓] LLM loaded")

    return dt_model, lr_model, vectorizer, llm, tokenizer


# ── LLM text generation ───────────────────────────────────────────────────

def generate_reasoning(llm, tokenizer, prompt, max_new_tokens=80):
    VOCAB_SIZE = 5000; MAX_LEN = 128
    PAD_ID = tokenizer.token_to_id("<pad>") or 0
    EOS_ID = tokenizer.token_to_id("<eos>") or 2
    BOS_ID = tokenizer.token_to_id("<bos>") or 1
    STOP   = {PAD_ID, EOS_ID}

    ids       = [min(i, VOCAB_SIZE-1) for i in tokenizer.encode(prompt).ids][:MAX_LEN-max_new_tokens-1]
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
            if nxt.item() in STOP:
                break
            input_ids = torch.cat([input_ids, nxt], dim=1)

    text = tokenizer.decode(input_ids[0].tolist())
    for t in ["<pad>", "<bos>", "<eos>"]:
        text = text.replace(t, "")
    return " ".join(text.split())


# ── Ensemble judge ────────────────────────────────────────────────────────

def judge(case_text, dt_model, lr_model, vectorizer, llm, tokenizer):
    # Decision Tree
    X_feat   = extract_features(case_text)
    dt_label = int(dt_model.predict(X_feat)[0])
    dt_proba = dt_model.predict_proba(X_feat)[0]

    # Logistic Regression
    X_tfidf  = vectorizer.transform([case_text])
    lr_label = int(lr_model.predict(X_tfidf)[0])
    lr_proba = lr_model.predict_proba(X_tfidf)[0]

    # Weighted ensemble
    ens_proba   = 0.4 * dt_proba + 0.6 * lr_proba
    final_label = int(ens_proba[1] >= 0.5)
    confidence  = ens_proba[final_label] * 100

    verdict  = "CONVICTED / APPEAL UPHELD" if final_label == 1 else "ACQUITTED / APPEAL DISMISSED"
    party    = "Prosecution / State wins"  if final_label == 1 else "Defense / Accused wins"

    # LLM reasoning
    prompt = ("The court held that the accused was convicted. The prosecution proved its case beyond reasonable doubt."
              if final_label == 1 else
              "The court held that the accused was acquitted. The prosecution failed to prove the case beyond reasonable doubt.")
    reasoning = generate_reasoning(llm, tokenizer, prompt)

    return {
        "verdict":    verdict,
        "party":      party,
        "label":      final_label,
        "confidence": round(confidence, 1),
        "dt_conf":    round(dt_proba[dt_label] * 100, 1),
        "lr_conf":    round(lr_proba[lr_label] * 100, 1),
        "dt_proba":   dt_proba.tolist(),
        "lr_proba":   lr_proba.tolist(),
        "reasoning":  reasoning,
    }


def print_verdict(result):
    icon = "🔴" if result["label"] == 1 else "🟢"
    print(f"\n{'='*60}")
    print(f"  {icon}  AI JUDGE — FINAL VERDICT")
    print(f"{'='*60}")
    print(f"  VERDICT        : {result['verdict']}")
    print(f"  WINNING PARTY  : {result['party']}")
    print(f"  CONFIDENCE     : {result['confidence']}%")
    print(f"{'─'*60}")
    print(f"  Model Breakdown:")
    print(f"    Decision Tree       : {result['dt_conf']}%")
    print(f"    Logistic Regression : {result['lr_conf']}%")
    print(f"    Ensemble (combined) : {result['confidence']}%")
    print(f"{'─'*60}")
    print(f"  REASONING (LLM generated):")
    print(f"  {result['reasoning']}")
    print(f"{'='*60}\n")


# ── Main ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("="*60)
    print("  AI JUDGE — PHASE 5: ENSEMBLE")
    print("="*60 + "\n")

    dt_model, lr_model, vectorizer, llm, tokenizer = load_all_models()

    test_cases = [
        ("Murder — Conviction upheld",
         "The accused was charged under Section 302 IPC for murder. The DNA forensic evidence confirmed the guilt. The eyewitness testimony was consistent and corroborated by medical evidence. The High Court upheld the conviction and sentenced the accused to life imprisonment."),
        ("Acquittal — Weak evidence",
         "The accused was acquitted by the Sessions Court. The prosecution failed to prove the case beyond reasonable doubt. The eyewitness testimony was contradictory. No forensic evidence was produced before the court."),
        ("Rape — Conviction",
         "The accused was convicted under Section 376 IPC for rape. The victim testimony was consistent and reliable. The DNA report matched the accused. The court sentenced the accused to ten years rigorous imprisonment."),
    ]

    for name, text in test_cases:
        print(f"\n{'─'*60}")
        print(f"  CASE: {name}")
        print(f"{'─'*60}")
        result = judge(text, dt_model, lr_model, vectorizer, llm, tokenizer)
        print_verdict(result)

    print("[✓] Phase 5 complete!")
    print("[→] Next: pip install streamlit  →  streamlit run app.py")