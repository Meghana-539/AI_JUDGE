"""
================================================================
build_dataset_from_pdfs.py
================================================================
Reads your JUDIS.NIC.IN Supreme Court PDFs and builds
training data for Decision Tree, Logistic Regression, and LLM.

USAGE:
    python build_dataset_from_pdfs.py

PUT ALL YOUR PDFs IN:  ai_judge/pdfs/
================================================================
"""

import os, re, json, random, gc
random.seed(42)

# ══════════════════════════════════════════════════
#  SETTINGS — Safe for 16GB RAM + VS Code open
# ══════════════════════════════════════════════════
MAX_PDFS    = 48294
MAX_WORDS   = 400

# ✅ BEST FIX: Dynamic path
PDF_FOLDER  =  'C:\\Users\\Sastra\\Documents\\ai_judge(final)\\ai_judge (2)\\ai_judge\\pdfs'
# ══════════════════════════════════════════════════

try:
    import pdfplumber
except ImportError:
    print("[!] Run this first:  pip install pdfplumber")
    exit(1)

# ── Cleaner ───────────────────────────────────────
def clean(text):
    if not text: return ""
    text = re.sub(r'http://JUDIS\.NIC\.IN[^\n]*', '', text)
    text = re.sub(r'SUPREME COURT OF INDIA\s+Page \d+ of \d+', '', text)
    text = re.sub(r'Page\s+\d+\s+of\s+\d+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = text.encode('ascii', errors='ignore').decode()
    return text.strip()

# ── Party extractor ───────────────────────────────
def get_parties(text):
    pet = resp = None
    m = re.search(r'PETITIONER[:\s]*\n([^\n]+)', text, re.IGNORECASE)
    if m: pet = m.group(1).strip()
    m = re.search(r'RESPONDENT[:\s]*\n([^\n]+)', text, re.IGNORECASE)
    if m: resp = m.group(1).strip()

    if not pet or not resp:
        m = re.search(
            r'([A-Z][A-Za-z\s\.\&]{3,50})\s+(?:Vs\.|VERSUS|vs\.)\s+([A-Z][A-Za-z\s\.\&]{3,50})',
            text
        )
        if m:
            if not pet:  pet  = m.group(1).strip()
            if not resp: resp = m.group(2).strip()

    def tidy(n):
        if not n: return None
        n = re.sub(r'\s+', ' ', n).strip()
        n = re.sub(r'\s*(ETC\.?|ORS\.?|&\s*ORS\.?).*$', '', n, flags=re.IGNORECASE).strip()
        return n[:60] if len(n) > 2 else None

    return tidy(pet) or "Petitioner", tidy(resp) or "Respondent"

# ── Label detector ────────────────────────────────
def get_label(text):
    tl = text.lower()
    conv = [
        'convicted','conviction upheld','appeal dismissed',
        'petition dismissed','sentence confirmed',
        'upheld the conviction','sentenced to life',
        'is dismissed','slp dismissed','guilty'
    ]
    acq = [
        'acquitted','acquittal','appeal allowed',
        'petition allowed','set aside the conviction',
        'not guilty','benefit of doubt',
        'is allowed','quashed','bail granted'
    ]
    c = sum(1 for s in conv if s in tl)
    a = sum(1 for s in acq  if s in tl)
    return 1 if c >= a else 0

# ── Get best text section ─────────────────────────
def get_text(text):
    m = re.search(r'JUDGMENT[:\s]*\n(.*)', text, re.DOTALL | re.IGNORECASE)
    if m:
        words = m.group(1).strip().split()
        return ' '.join(words[:MAX_WORDS])

    words = text.split()
    start = int(len(words) * 0.4)
    return ' '.join(words[start : start + MAX_WORDS])

# ── Process single PDF ────────────────────────────
def process_one(fpath):
    try:
        raw = ""
        with pdfplumber.open(fpath) as pdf:
            for page in pdf.pages:
                pt = page.extract_text()
                if pt:
                    raw += pt + "\n"
                if len(raw.split()) > 1000:
                    break

        if not raw.strip() or len(raw.split()) < 20:
            return None

        cleaned  = clean(raw)
        pet, resp= get_parties(raw)
        label    = get_label(cleaned)
        text_out = get_text(cleaned)

        del raw, cleaned
        gc.collect()

        return {
            "text": text_out,
            "label": label,
            "petitioner": pet,
            "respondent": resp,
            "filename": os.path.basename(fpath)
        }

    except:
        return None

# ── MAIN ──────────────────────────────────────────
if __name__ == "__main__":

    print("=" * 58)
    print("  AI JUDGE — Build Dataset from JUDIS PDFs")
    print("=" * 58)

    print(f"\n📂 Looking for PDFs in:\n{PDF_FOLDER}\n")

    if not os.path.exists(PDF_FOLDER):
        print(f"[!] Folder not found:\n{PDF_FOLDER}")
        exit(1)

    all_pdfs = sorted([
        os.path.join(PDF_FOLDER, f)
        for f in os.listdir(PDF_FOLDER)
        if f.lower().endswith('.pdf')
    ])

    if not all_pdfs:
        print("[!] No PDFs found inside folder")
        exit(1)

    print(f"✅ Found {len(all_pdfs)} PDFs\n")

    samples = []
    for i, fpath in enumerate(all_pdfs[:MAX_PDFS], 1):
        res = process_one(fpath)
        if res:
            samples.append(res)

        if i % 50 == 0:
            print(f"Processed {i} PDFs...")

    print(f"\n✅ Extracted {len(samples)} samples")

    # Save simple output
    with open("train_data.json", "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)

    print("\n🎉 DONE! Dataset created successfully.")