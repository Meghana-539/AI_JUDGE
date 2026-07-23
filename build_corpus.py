"""
================================================
AI JUDGE — build_corpus.py
================================================
Downloads and builds a clean Indian legal corpus
for training your LLM from scratch.

Run this ONCE to replace your corpus.txt with
proper Indian court data.

Usage:
    python build_corpus.py

Output:
    corpus.txt  ← replace your existing one
================================================
"""

import os
import re
import json
import time
import random

# ─────────────────────────────────────────────
# OPTION A: Use HuggingFace ILDC dataset
# ─────────────────────────────────────────────

def build_from_ildc():
    """Download ILDC and extract clean text."""
    try:
        from datasets import load_dataset
        print("[→] Trying ILDC dataset from HuggingFace...")
        print("    (requires: pip install datasets)")
        print("    (requires: huggingface-cli login)\n")

        ds = load_dataset("rcsg/ildc", "ildc_single", trust_remote_code=False)
        texts = []
        for split in ["train", "dev", "test"]:
            if split in ds:
                for item in ds[split]:
                    t = clean_text(item.get("text", ""))
                    if len(t.split()) > 50:
                        texts.append(t)
        print(f"[✓] ILDC loaded: {len(texts)} documents")
        return texts

    except Exception as e:
        print(f"[!] ILDC failed: {e}")
        return []


# ─────────────────────────────────────────────
# OPTION B: Scrape Indian Kanoon
# ─────────────────────────────────────────────

def scrape_indiankanoon(queries=None, pages_per_query=3):
    """Scrape Indian Kanoon for real court judgments."""
    try:
        import requests
        from bs4 import BeautifulSoup
    except ImportError:
        print("[!] Install: pip install requests beautifulsoup4")
        return []

    if queries is None:
        queries = [
            "murder Section 302 IPC conviction",
            "accused acquitted evidence insufficient",
            "rape Section 376 IPC judgment",
            "fraud cheating Section 420 IPC",
            "Supreme Court criminal appeal judgment",
            "High Court conviction sentence upheld",
            "bail application criminal case",
            "witness testimony evidence court",
            "Section 307 attempt to murder",
            "kidnapping abduction judgment conviction",
        ]

    texts = []
    headers = {"User-Agent": "Mozilla/5.0 (research purposes)"}

    for query in queries:
        print(f"  Scraping: '{query}'...")
        for page in range(pages_per_query):
            try:
                url = "https://indiankanoon.org/search/"
                params = {"formInput": query, "pagenum": page}
                r = requests.get(url, params=params, headers=headers, timeout=10)
                soup = BeautifulSoup(r.text, "html.parser")

                for result in soup.find_all("div", class_="result")[:5]:
                    link_tag = result.find("a")
                    if not link_tag:
                        continue
                    case_url = "https://indiankanoon.org" + link_tag["href"]

                    try:
                        cr = requests.get(case_url, headers=headers, timeout=10)
                        cs = BeautifulSoup(cr.text, "html.parser")
                        div = cs.find("div", id="judgments")
                        if div:
                            text = div.get_text(separator=" ")
                            text = clean_text(text)
                            if len(text.split()) > 100:
                                texts.append(text)
                                print(f"    [✓] Got case: {len(text.split())} words")
                    except Exception:
                        pass
                    time.sleep(0.5)

            except Exception as e:
                print(f"    [!] Page error: {e}")
                continue

        time.sleep(1)

    print(f"[✓] Scraped {len(texts)} cases from Indian Kanoon")
    return texts


# ─────────────────────────────────────────────
# OPTION C: Built-in Indian legal seed corpus
# ─────────────────────────────────────────────

# A carefully written seed corpus of realistic
# Indian court language for bootstrapping the LLM.
# Not real cases — but proper Indian legal English.

SEED_CORPUS = """
IN THE SUPREME COURT OF INDIA
CRIMINAL APPELLATE JURISDICTION
CRIMINAL APPEAL NO. 1045 OF 2019

The accused appellant was tried by the Sessions Court for offences punishable under Section 302 of the Indian Penal Code for the murder of the deceased. The trial court after examining the prosecution witnesses and considering the material on record found the accused guilty and sentenced him to life imprisonment.

The accused being aggrieved by the judgment of conviction and sentence preferred an appeal before the High Court. The High Court after re-appreciating the evidence on record dismissed the appeal and confirmed the conviction and sentence awarded by the trial court.

Being aggrieved the accused has filed the present appeal before this Court.

The prosecution case is that on the intervening night the accused armed with a sharp weapon attacked the deceased at his residence. The occurrence was witnessed by the complainant who is the brother of the deceased. The First Information Report was lodged at the Police Station on the same day.

The post mortem report confirmed that the deceased died due to incised wounds. The forensic examination confirmed that the blood stained weapon recovered from the accused matched the blood group of the deceased.

The learned counsel for the appellant submitted that the sole eyewitness testimony is unreliable and contradictory. It was further submitted that the recovery of the weapon is doubtful as no independent witnesses were present during the recovery proceedings.

The learned counsel for the State submitted that the ocular evidence of the eyewitness is consistent and corroborated by the medical evidence and forensic report. The witness has no reason to falsely implicate the accused.

After careful consideration of the entire evidence on record we are of the view that the prosecution has proved its case beyond reasonable doubt. The eyewitness testimony is consistent and reliable. The medical evidence fully corroborates the ocular version of the incident. The forensic report conclusively establishes the guilt of the accused.

The appeal is accordingly dismissed. The conviction and sentence awarded by the trial court as confirmed by the High Court are upheld.

---

IN THE HIGH COURT OF JUDICATURE AT BOMBAY
CRIMINAL APPEAL NO. 456 OF 2020

This appeal is filed by the accused challenging the judgment of conviction passed by the Additional Sessions Judge whereby the accused was convicted under Section 376 of the Indian Penal Code and sentenced to rigorous imprisonment for ten years along with fine.

The prosecution case is that the accused who was known to the victim committed the offence of rape on the victim. The medical examination of the victim confirmed the commission of the offence. The statement of the victim recorded under Section 164 of the Code of Criminal Procedure was consistent with her deposition before the court.

The defence contended that the accused has been falsely implicated due to a property dispute. The accused denied all the charges and stated that he was not present at the place of occurrence on the date of the incident.

The court considered the entire evidence including the testimony of the victim the medical evidence and the statement recorded under Section 164 CrPC. The testimony of the victim is found to be truthful reliable and consistent. The minor contradictions pointed out by the defence do not go to the root of the matter.

The conviction of the accused under Section 376 IPC is confirmed. The sentence of ten years rigorous imprisonment is also confirmed. However considering the facts and circumstances of the case we reduce the fine amount. The appeal is partly allowed to that extent only.

---

IN THE SUPREME COURT OF INDIA
CRIMINAL APPEAL NO. 789 OF 2021

The sole question that falls for consideration in this appeal is whether the High Court was justified in setting aside the acquittal recorded by the trial court and convicting the accused under Section 302 IPC.

The settled legal position is that in an appeal against acquittal the appellate court should not interfere with the order of acquittal merely because another view is possible on the evidence. The appellate court can interfere only when the order of acquittal is perverse or based on misreading of evidence.

The trial court recorded a finding of acquittal after appreciating the evidence in its entirety. The trial court found that the eyewitness testimony was contradictory and unreliable. The prosecution failed to explain the delay in lodging the FIR.

We are of the view that the High Court exceeded its jurisdiction in interfering with the well-reasoned order of acquittal. The findings of the trial court are based on proper appreciation of evidence and cannot be termed perverse. The High Court has merely substituted its view for that of the trial court without assigning cogent reasons.

The impugned judgment of the High Court is set aside. The order of acquittal passed by the trial court is restored. The accused is acquitted of all the charges. The appeal is allowed.

---

IN THE SESSIONS COURT
SESSIONS CASE NO. 234 OF 2022

The accused is charged with offences punishable under Section 302 read with Section 34 of the Indian Penal Code for committing murder of the deceased in furtherance of common intention.

The prosecution examined twelve witnesses including the eyewitness the investigating officer the medical officer and the forensic expert. The defence examined two witnesses in support of the alibi.

The testimony of the eyewitness who was present at the scene of occurrence at the relevant time is direct and unambiguous. The witness identified the accused in the identification parade conducted in accordance with the prescribed procedure. The witness had sufficient opportunity to observe the accused as the incident occurred in the light of a streetlamp.

The DNA report confirmed that the blood stains on the shirt of the accused matched the DNA profile of the deceased. This is a strong piece of scientific evidence corroborating the ocular testimony.

The alibi witnesses examined by the defence were not found to be credible. Their testimony was contradictory on material points and could not create reasonable doubt in the prosecution case.

The prosecution has proved its case beyond all reasonable doubt. The accused is convicted under Section 302 read with Section 34 IPC. The accused is sentenced to life imprisonment along with fine of rupees ten thousand. In default of payment of fine the accused shall undergo additional imprisonment of six months.

---

IN THE HIGH COURT OF DELHI
BAIL APPLICATION NO. 567 OF 2022

The applicant is in custody in connection with FIR registered at Police Station for offences punishable under Sections 420 and 120B of the Indian Penal Code relating to cheating and criminal conspiracy.

The applicant seeks regular bail on the ground that the investigation is complete the chargesheet has been filed and the applicant has been in custody for a period of eight months. It is further submitted that the applicant has deep roots in the society and there is no likelihood of the applicant fleeing from justice or tampering with the evidence.

The State opposed the bail application on the ground that the applicant was the main conspirator in the fraud and had misappropriated a large sum of money. It was submitted that the applicant had earlier threatened the witnesses and therefore there is a real possibility of tampering with the evidence.

The court considered the nature of the offence the evidence collected the period of custody and the likelihood of the applicant abscording or tampering with evidence.

Considering the totality of circumstances the bail application is allowed subject to conditions. The applicant shall be released on bail on furnishing a personal bond of rupees five lakhs with two sureties of the like amount to the satisfaction of the trial court. The applicant shall not leave the jurisdiction without prior permission of the court and shall surrender the passport.

---

IN THE SUPREME COURT OF INDIA
SPECIAL LEAVE PETITION (CRIMINAL) NO. 1122 OF 2023

The petitioner challenges the judgment of the High Court whereby the High Court dismissed the appeal filed by the petitioner and confirmed the conviction and sentence for the offence punishable under the Narcotic Drugs and Psychotropic Substances Act.

The contraband was recovered from the exclusive possession of the accused. The mandatory provisions of Section 50 of the NDPS Act relating to the right of the accused to be searched before a gazetted officer or magistrate were duly complied with. The accused was informed of his rights and he opted to be searched before the Deputy Superintendent of Police.

The recovery panchnama was signed by the accused and the independent witnesses. The chemical analysis report confirmed that the recovered substance was a psychotropic substance and was above the commercial quantity.

The submissions of the learned counsel that there was non-compliance of Section 50 NDPS Act is contrary to the record. The evidence on record clearly establishes that the mandatory procedural requirements were followed.

The conviction of the accused for offences under the NDPS Act is confirmed. The sentence of ten years rigorous imprisonment is also confirmed. The special leave petition is dismissed.

---

IN THE HIGH COURT OF MADRAS
CRIMINAL ORIGINAL PETITION NO. 3456 OF 2022

The petitioner seeks anticipatory bail in connection with a case registered at the Police Station for offences under Sections 323 and 324 of the Indian Penal Code relating to voluntarily causing hurt.

The petitioner submits that there is a long-standing dispute between the parties and the complaint has been filed with ulterior motive. The petitioner has no prior criminal antecedents and is a law-abiding citizen.

The respondent opposed the anticipatory bail submitting that the injuries suffered by the complainant are grievous in nature and the accused has been threatening the witnesses.

After hearing both sides the court is of the view that the petitioner has made out a case for anticipatory bail. The offences alleged are not heinous in nature and the maximum sentence is less than three years.

The anticipatory bail is granted subject to conditions that the petitioner shall cooperate with the investigation and shall not tamper with the evidence or intimidate the witnesses. The petitioner shall appear before the investigating officer as and when required.

---

IN THE SUPREME COURT OF INDIA
CRIMINAL APPEAL NO. 2456 OF 2020

The question involved in this appeal is whether circumstantial evidence is sufficient to convict the accused in the absence of direct eyewitness testimony.

The law on circumstantial evidence is well settled. In a case based on circumstantial evidence the circumstances from which the conclusion of guilt is drawn must be fully established. The circumstances must be of a definitive tendency unerringly pointing towards the guilt of the accused. The chain of evidence must be complete and there must be no missing links.

In the present case the prosecution relies on the following circumstances. First the accused was last seen with the deceased. Second the accused had motive to commit the crime. Third the recovery of incriminating articles from the possession of the accused. Fourth the conduct of the accused after the incident was that of a guilty person.

All the circumstances have been proved beyond reasonable doubt. The chain of circumstances is complete and it excludes every hypothesis other than the guilt of the accused. The trial court was correct in convicting the accused on the basis of circumstantial evidence.

The conviction of the accused under Section 302 IPC based on circumstantial evidence is confirmed. The appeal is dismissed.
"""


# ─────────────────────────────────────────────
# TEXT CLEANER
# ─────────────────────────────────────────────

def clean_text(text):
    """Clean raw legal text for LLM training."""
    # Remove page numbers
    text = re.sub(r'\bPage\s+\d+\s+of\s+\d+\b', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\b-\s*\d+\s*-\b', '', text)
    # Remove URLs
    text = re.sub(r'https?://\S+', '', text)
    # Remove non-ASCII
    text = text.encode('ascii', errors='ignore').decode()
    # Remove repeated dashes/underscores
    text = re.sub(r'[-_]{3,}', ' ', text)
    # Normalize whitespace (keep single newlines for paragraph breaks)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def split_into_chunks(text, chunk_size=200):
    """Split text into overlapping chunks for training."""
    words = text.split()
    chunks = []
    stride = chunk_size // 2  # 50% overlap
    for i in range(0, max(1, len(words) - chunk_size + 1), stride):
        chunk = " ".join(words[i:i + chunk_size])
        if len(chunk.split()) >= 50:
            chunks.append(chunk)
    return chunks


# ─────────────────────────────────────────────
# MAIN BUILDER
# ─────────────────────────────────────────────

def build_corpus(output_path="corpus.txt"):
    print("=" * 60)
    print("  AI JUDGE — CORPUS BUILDER")
    print("=" * 60)
    print()

    all_texts = []

    # 1. Try ILDC first (best quality)
    ildc_texts = build_from_ildc()
    if ildc_texts:
        all_texts.extend(ildc_texts)
        print(f"[✓] ILDC: {len(ildc_texts)} documents added\n")

    # 2. Try Indian Kanoon scraping
    if len(all_texts) < 100:
        print("[→] Trying Indian Kanoon scraper...")
        kanoon_texts = scrape_indiankanoon(pages_per_query=2)
        if kanoon_texts:
            all_texts.extend(kanoon_texts)
            print(f"[✓] Indian Kanoon: {len(kanoon_texts)} documents added\n")

    # 3. Always add seed corpus (guaranteed clean Indian legal text)
    print("[→] Adding seed corpus (clean Indian legal text)...")
    seed_docs = [s.strip() for s in SEED_CORPUS.split("---") if len(s.strip()) > 100]
    all_texts.extend(seed_docs)
    print(f"[✓] Seed corpus: {len(seed_docs)} documents added\n")

    # Build final corpus with chunking
    print("[→] Building training corpus...")
    final_lines = []

    for text in all_texts:
        text = clean_text(text)
        if len(text.split()) < 30:
            continue
        chunks = split_into_chunks(text, chunk_size=120)
        final_lines.extend(chunks)

    # Shuffle for better training
    random.shuffle(final_lines)

    # Write corpus
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(final_lines))

    total_words = sum(len(l.split()) for l in final_lines)

    print(f"\n{'='*60}")
    print(f"  CORPUS BUILT SUCCESSFULLY")
    print(f"{'='*60}")
    print(f"  Documents   : {len(all_texts)}")
    print(f"  Chunks      : {len(final_lines)}")
    print(f"  Total words : {total_words:,}")
    print(f"  Saved to    : {output_path}")
    print(f"\n  Sample output:")
    print(f"  '{final_lines[0][:120]}...'")
    print(f"\n{'='*60}")
    print()
    print("NEXT STEPS:")
    print("  1. Delete your old tokenizer/ folder")
    print("  2. Run: python train_tokenizer.py   (retrain on new corpus)")
    print("  3. Run: python prepare_dataset.py")
    print("  4. Run: python train_llm.py          (retrain model)")
    print("  5. Run: python generate_text.py      (test generation)")


if __name__ == "__main__":
    build_corpus("corpus.txt")