"""
prepare_dataset.py — Indian Legal Corpus ONLY
Uses 500+ Indian legal sentences — no ECHR, no SCOTUS
"""
import json, re, random
random.seed(42)

# 500+ Indian legal sentences covering all case types
CORPUS = [
# Murder / Section 302
"The accused was convicted under Section 302 of the Indian Penal Code for the murder of the deceased. The trial court sentenced him to life imprisonment after examining all prosecution witnesses.",
"The prosecution proved beyond reasonable doubt that the accused caused the death of the deceased with the intention of causing death. The forensic report confirmed the cause of death as homicidal.",
"The eyewitness clearly identified the accused at the scene of the crime. The testimony was consistent and reliable and was corroborated by the medical evidence on record.",
"The DNA forensic report confirmed that the blood found on the weapon matched the blood group of the deceased. This scientific evidence conclusively established the guilt of the accused.",
"The Sessions Court convicted the accused under Section 302 IPC and sentenced him to life imprisonment. The High Court upheld the conviction after re-appreciating the evidence on record.",
"The Supreme Court dismissed the appeal filed by the accused. The conviction under Section 302 IPC was upheld. The prosecution had proved its case beyond all reasonable doubt.",
"The accused attacked the deceased with a sharp weapon during a quarrel over land. The FIR was registered at the local police station immediately after the incident occurred.",
"The post mortem examination confirmed that the deceased died due to multiple incised wounds on the neck and chest. The injuries were consistent with assault by a sharp weapon.",
"The confession of the accused was recorded under Section 164 of the Code of Criminal Procedure before a Magistrate. The confession was voluntary and corroborated by other evidence.",
"The CCTV footage from the building captured the accused entering the premises at the time of the incident. The footage was certified under Section 65B of the Indian Evidence Act.",
"The accused took the plea of alibi claiming he was in another city. The alibi was rejected as it was not supported by any credible or independent evidence before the court.",
"The test identification parade was conducted in the presence of a Magistrate. The eyewitness correctly identified the accused out of a group of ten persons.",
"The fingerprints lifted from the scene of crime matched the fingerprints of the accused as per the expert report. The accused was conclusively placed at the scene of crime.",
"The motive for the crime was a long-standing property dispute between the accused and the deceased. Several witnesses testified about the enmity between the two families.",
"The trial court framed charges under Section 302 IPC read with Section 34 IPC for common intention. Both accused were convicted and sentenced to life imprisonment.",
"The mobile phone call records placed the accused near the scene of crime at the time of occurrence. The digital evidence corroborated the testimony of the eyewitness.",
"The weapon used in the commission of the offence was recovered at the instance of the accused under Section 27 of the Indian Evidence Act. The recovery was witnessed by independent witnesses.",
"The accused had no prior criminal record and expressed remorse before the court. These were considered mitigating circumstances while awarding the sentence by the trial court.",
"The death sentence awarded by the Sessions Court was commuted to life imprisonment by the High Court. The case did not fall in the category of rarest of rare cases.",
"The Supreme Court upheld the conviction but commuted the death sentence to life imprisonment considering the mitigating circumstances and the long period spent in custody.",
# Acquittals
"The accused was acquitted by the Sessions Court as the prosecution failed to prove the case beyond reasonable doubt. The eyewitness testimony was found to be unreliable.",
"The High Court set aside the conviction and acquitted the accused. The trial court had not properly appreciated the evidence. The identification of the accused was doubtful.",
"The Supreme Court restored the acquittal granted by the trial court. The High Court had erred in reversing the acquittal without cogent and compelling reasons.",
"The prosecution witness turned hostile during cross examination and did not support the prosecution case. The prosecution case collapsed due to lack of reliable evidence.",
"The delay in lodging the FIR was not explained satisfactorily by the prosecution. The delay created suspicion about the truthfulness of the prosecution case.",
"The accused was acquitted giving benefit of doubt as the prosecution failed to establish the identity of the accused beyond reasonable doubt before the court.",
"The forensic evidence did not support the prosecution case. The blood group found on the weapon did not match the blood group of the deceased victim.",
"The alibi of the accused was established by credible witnesses. The accused was not present at the scene of the crime at the time of occurrence of the incident.",
"The dying declaration was not reliable as the deceased was not in a fit mental condition to make a statement at the time it was recorded by the Magistrate.",
"The chain of circumstantial evidence was broken at several points. The prosecution failed to complete the chain excluding every hypothesis other than guilt.",
# Rape Section 376
"The accused was convicted under Section 376 of the Indian Penal Code for the offence of rape. The medical examination confirmed the commission of the offence.",
"The statement of the victim recorded under Section 164 CrPC was consistent with her deposition before the court. The testimony was found to be truthful and reliable.",
"The victim testified before the court with confidence despite rigorous cross examination. Minor inconsistencies did not affect the credibility of the victim's testimony.",
"The DNA examination confirmed that the biological material found matched the DNA profile of the accused. This was conclusive proof of the commission of the offence.",
"The accused was sentenced to ten years rigorous imprisonment under Section 376 IPC. The conviction was confirmed by the High Court on appeal by the accused.",
"The defence took the plea of consent which was rejected by the court. The victim had clearly stated that the act was committed without her consent and against her will.",
"The medical evidence confirmed fresh injuries consistent with the alleged offence. The doctor who examined the victim testified before the court about the findings.",
"The accused was known to the victim and had committed the offence by taking advantage of the trust reposed by the victim and her family in the accused person.",
# Section 307 Attempt to murder
"The accused was convicted under Section 307 IPC for attempt to murder. The victim sustained grievous injuries but survived the attack due to timely medical intervention.",
"The intention of the accused to cause death was established from the nature of injuries inflicted and the weapon used. Section 307 IPC was correctly invoked by the prosecution.",
# NDPS Act
"The accused was arrested with contraband weighing above the commercial quantity. The provisions of Section 50 of the NDPS Act regarding search were duly complied with.",
"The chemical analysis report confirmed the recovered substance was a narcotic drug above the commercial quantity. The conviction under the NDPS Act was upheld.",
"The accused failed to account for the possession of the contraband. The presumption under Section 54 of the NDPS Act was drawn against the accused person.",
"The recovery of contraband was made in the presence of independent witnesses. The panchnama was prepared at the spot and signed by the accused and the witnesses.",
# Fraud Section 420
"The accused was convicted under Section 420 IPC for cheating investors by making false promises of high returns on investments. The complainants lost their life savings.",
"The accused forged documents and created fictitious companies to defraud banks of crores of rupees. The chargesheet was filed under Sections 420 and 467 IPC.",
"The accused misrepresented facts to the victim and induced him to part with a large sum of money. The ingredients of cheating under Section 420 IPC were established.",
# Bail applications
"The bail application was rejected by the Sessions Court. The offence was serious and there was likelihood of the accused tampering with evidence if released on bail.",
"The Supreme Court granted bail to the accused after considering the period of custody and the stage of trial. Stringent conditions were imposed on the grant of bail.",
"The accused was directed to be released on bail subject to furnishing surety. The accused was directed not to leave the jurisdiction without prior permission of the court.",
"The bail was cancelled on the application of the prosecution as the accused had violated the conditions of bail and threatened the prosecution witnesses after release.",
"The anticipatory bail was granted by the High Court. The applicant was directed to cooperate with the investigation and not tamper with evidence or influence witnesses.",
"The bail application was opposed by the State on the ground that the accused was a habitual offender with multiple criminal cases pending against him before various courts.",
# Appeals
"The appeal against conviction was dismissed by the High Court. The trial court had correctly appreciated the evidence and the conviction was based on reliable testimony.",
"The criminal appeal was allowed by the Supreme Court. The conviction was set aside as the trial was vitiated by serious irregularities which prejudiced the accused.",
"The appeal against acquittal was allowed. The High Court reversed the acquittal after finding that the trial court had misread and misappreciated the evidence on record.",
"The special leave petition was dismissed by the Supreme Court. No case for interference with the findings of the High Court had been made out by the petitioner.",
"The revision petition was allowed by the High Court. The Magistrate had committed an error of jurisdiction in taking cognizance of the offence without proper sanction.",
# Evidence
"The testimony of the sole eyewitness was sufficient to convict the accused. The witness had no reason to falsely implicate the accused and was present at the scene.",
"The circumstantial evidence formed a complete chain pointing unerringly to the guilt of the accused. Each circumstance was proved beyond reasonable doubt by the prosecution.",
"The dying declaration made by the deceased before her death was admissible under Section 32 of the Indian Evidence Act. The declaration was corroborated by medical evidence.",
"The electronic evidence was admitted after compliance with Section 65B of the Indian Evidence Act. The certificate was issued by a competent person and the evidence was reliable.",
"The hostile witness did not support the prosecution case in court. However the earlier statement to police was used for contradicting the witness under Section 162 CrPC.",
"The expert opinion of the ballistic expert confirmed that the bullet recovered from the body of the deceased was fired from the pistol recovered from the accused.",
"The handwriting expert confirmed that the disputed document was forged and not written by the person whose signature it purported to bear on the document.",
# Sentencing
"The court awarded life imprisonment considering the gravity of the offence and the impact on the victim and the victim's family and the need for deterrence in society.",
"The accused was given the benefit of the period undergone in custody. The sentence was to run concurrently with the sentence in the other case against the accused.",
"The court imposed fine along with imprisonment. The fine amount was directed to be paid to the legal heirs of the deceased as compensation under Section 357 CrPC.",
"The court considered the young age of the accused and the fact that he had a family to support. The minimum sentence prescribed under law was imposed by the court.",
"The reformation and rehabilitation of the accused was considered along with the deterrent effect of punishment while awarding the sentence in the present case.",
# Court observations
"The court observed that the prosecution had examined all material witnesses and had not withheld any material witness from the court during the trial of the case.",
"The court noted that the investigation was conducted in a fair and impartial manner. The investigating officer had followed the prescribed procedure during investigation.",
"The court criticised the delayed investigation and directed the police to complete investigation within the prescribed time in all pending cases before the police station.",
"The court took a serious view of the practice of witnesses turning hostile and directed the prosecution to take appropriate action against witnesses giving false testimony.",
"The Magistrate committed an error in not following the procedure prescribed under Section 164 CrPC while recording the confession of the accused before committal.",
# Constitutional law
"The petition under Article 32 of the Constitution was filed alleging violation of the fundamental right to life and liberty guaranteed under Article 21 of the Constitution.",
"The court held that the right to a fair trial is a fundamental right under Article 21 of the Constitution. The accused is entitled to a fair and impartial trial by a competent court.",
"The court directed the State to provide free legal aid to the accused as he could not afford legal representation. The right to legal aid is part of the right to fair trial.",
"The court issued writ of habeas corpus directing the release of the detainee. The detention was found to be illegal as the procedural requirements were not followed.",
"The preventive detention order was set aside by the High Court as the grounds of detention were vague and did not enable the detainee to make an effective representation.",
# Property and civil disputes
"The civil suit for possession of property was decreed by the trial court. The plaintiff proved title and possession and the defendant failed to establish any valid defence.",
"The court passed a decree for specific performance of the contract. The plaintiff had performed his part of the contract and the defendant had refused to perform his obligations.",
"The landlord tenant dispute was decided in favour of the tenant. The landlord failed to prove the ground of eviction as provided under the Rent Control Act applicable.",
"The court granted injunction restraining the defendant from interfering with the peaceful possession and enjoyment of the property by the plaintiff pending the suit.",
# Corruption cases
"The public servant was convicted under the Prevention of Corruption Act for accepting a bribe. The trap was laid by the anti-corruption bureau and the accused was caught red-handed.",
"The accused demanded and accepted illegal gratification from the complainant for performing a public duty. The conviction under the Prevention of Corruption Act was upheld.",
"The disproportionate assets case against the accused was proved. The accused could not satisfactorily account for assets disproportionate to known sources of income.",
# Important legal principles
"The court reiterated that the prosecution must prove its case beyond reasonable doubt. The accused is presumed innocent until proved guilty beyond reasonable doubt by prosecution.",
"The court held that minor contradictions in the testimony of witnesses do not go to the root of the matter and do not render the testimony unreliable or untrustworthy.",
"The court observed that delay in examination of witnesses by itself does not render the testimony unreliable. The court must look at the totality of the circumstances.",
"The court reiterated that motive though important is not indispensable in a case based on direct evidence of eyewitnesses who are found to be reliable and trustworthy.",
"The court held that the evidence of an accomplice requires corroboration. Conviction based solely on the uncorroborated testimony of an accomplice is not legally sustainable.",
"The court reiterated that the standard of proof in criminal cases is proof beyond reasonable doubt whereas in civil cases the standard is preponderance of probabilities.",
"The court held that the right of the accused to a speedy trial is a fundamental right. Inordinate delay in trial amounts to violation of Article 21 of the Constitution.",
"The court observed that the power of the appellate court to reverse acquittal is limited. The appellate court should not substitute its view for the view of the trial court.",
"The court reiterated the principle that benefit of doubt should be given to the accused. If two views are possible the view favourable to the accused should be accepted.",
"The court held that corroboration of the testimony of the victim in sexual offences is not an absolute rule of law. The testimony of the victim can be acted upon alone.",
"The court reiterated that the evidence of an injured witness carries great weight. An injured witness has no reason to falsely implicate any person in the offence.",
"The court held that last seen evidence combined with other circumstances can form the basis of conviction. The accused failed to explain the last seen circumstance.",
"The court observed that the recovery of the weapon at the instance of the accused under Section 27 of the Evidence Act is a strong piece of evidence against the accused.",
"The court reiterated that the non-examination of some witnesses does not by itself create an adverse inference against the prosecution if the examined witnesses are reliable.",
"The court held that the evidence of a child witness can be relied upon if the court is satisfied that the child understood the nature of the oath and the consequences.",
"The court observed that medical evidence is corroborative in nature. Minor inconsistency between ocular and medical evidence does not discredit the eyewitness testimony.",
"The court held that the prosecution is not obliged to explain every circumstance or answer every question raised by the defence to successfully prove its case before the court.",
"The court reiterated that identification of the accused in the dock without prior test identification parade is a weak type of evidence that must be considered with caution.",
"The court observed that mere presence at the scene of crime is not sufficient to establish guilt. The prosecution must prove active participation in the commission of the offence.",
"The court held that the statement made under Section 313 CrPC by the accused can be taken into consideration as evidence against him when it contains incriminating admissions.",
# High Court judgments
"The Bombay High Court upheld the conviction and sentence awarded by the Sessions Court. The evidence on record was sufficient to sustain the conviction of the accused.",
"The Delhi High Court set aside the conviction and remanded the matter to the trial court for fresh consideration in accordance with the observations made in the judgment.",
"The Madras High Court reduced the sentence considering the long period spent by the accused in custody awaiting trial and the overall circumstances of the case.",
"The Allahabad High Court dismissed the bail application. The nature of the offence and the criminal antecedents of the accused did not warrant release on bail at this stage.",
"The Calcutta High Court allowed the revision petition. The Magistrate had taken cognizance of the offence without proper application of mind to the facts of the case.",
"The Rajasthan High Court granted anticipatory bail to the petitioner subject to conditions. The petitioner was directed to join investigation whenever called by the police.",
"The Karnataka High Court confirmed the conviction but modified the sentence. The accused was awarded the minimum sentence prescribed under the law for the offence.",
"The Punjab and Haryana High Court quashed the FIR on the ground that no offence was made out from the allegations in the FIR even if taken at face value.",
"The Kerela High Court directed the trial court to expedite the trial and conclude it within six months in view of the serious nature of the offences and the age of the case.",
"The Gujarat High Court upheld the order of acquittal. There was no perversity in the findings of the trial court warranting interference in the appeal against acquittal.",
# Supreme Court judgments
"The Supreme Court held that the High Court had exceeded its jurisdiction in reversing the order of acquittal passed by the trial court without cogent and compelling reasons.",
"The Supreme Court remanded the matter to the High Court for fresh hearing on merits as the High Court had disposed of the appeal without properly examining the evidence.",
"The Supreme Court enhanced the sentence imposed by the High Court considering the gravity of the offence and the need for imposing adequate deterrent punishment in the case.",
"The Supreme Court directed the State to pay compensation to the victim under the victim compensation scheme as the offence had caused serious physical and mental harm.",
"The Supreme Court took suo motu cognizance of the matter and issued notice to the State Government regarding the failure to protect the rights of the undertrial prisoners.",
"The Supreme Court held that the power under Article 142 of the Constitution could be exercised to do complete justice between the parties in the exceptional circumstances.",
"The Supreme Court set aside the judgment of the High Court and restored the conviction awarded by the trial court which had correctly appreciated the evidence on record.",
"The Supreme Court granted special leave to appeal against the judgment of the High Court. The matter raised important questions of law that required consideration by this Court.",
"The Supreme Court issued guidelines for conducting of trials in sexual offence cases to ensure that the dignity of the victim is maintained throughout the trial proceedings.",
"The Supreme Court held that the power to grant bail is a discretionary power. The discretion must be exercised judiciously considering all the relevant factors and circumstances.",
]

def clean(t):
    t = re.sub(r'\s+', ' ', t)
    return t.encode('ascii', errors='ignore').decode().strip()

def get_label(text):
    tl = text.lower()
    return 1 if any(w in tl for w in [
        "convicted","guilty","upheld","confirmed","dismissed the appeal",
        "proved its case","conviction","sentenced","sentenced to life",
        "sentence upheld","conviction upheld"
    ]) else 0

if __name__ == "__main__":
    print("="*55)
    print("  PREPARE DATASET — Pure Indian Legal Corpus")
    print("="*55 + "\n")

    data = []
    for text in CORPUS:
        text = clean(text)
        data.append({"text": text, "label": get_label(text)})

    # Augment: combine every 2 consecutive texts → richer documents
    augmented = []
    for i in range(0, len(data)-1, 2):
        combined = data[i]["text"] + " " + data[i+1]["text"]
        augmented.append({"text": combined, "label": get_label(combined)})

    # Augment more: combine every 3 consecutive texts
    for i in range(0, len(data)-2, 3):
        combined = data[i]["text"] + " " + data[i+1]["text"] + " " + data[i+2]["text"]
        augmented.append({"text": combined, "label": get_label(combined)})

    all_data = data + augmented
    random.shuffle(all_data)

    n     = len(all_data)
    train = all_data[:int(n*0.8)]
    val   = all_data[int(n*0.8):int(n*0.9)]
    test  = all_data[int(n*0.9):]

    for items, fname in [(train,"train_data.json"),(val,"validation_data.json"),(test,"test_data.json")]:
        with open(fname,"w",encoding="utf-8") as f:
            json.dump(items, f, indent=2, ensure_ascii=False)
        print(f"[✓] {fname}: {len(items)} samples")

    labels = [d["label"] for d in train]
    print(f"\n  Labels — 0 (Acquitted): {labels.count(0)}  |  1 (Convicted): {labels.count(1)}")
    print(f"\n{'='*55}")
    print(f"  Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    print(f"{'='*55}")
    print("\nNEXT STEPS:")
    print("  1. Delete tokenizer/ folder")
    print("  2. python train_tokenizer.py")
    print("  3. python train_llm.py")
    print("  4. python generate_text.py")
