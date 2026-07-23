"""
================================================================
AI JUDGE — PHASE 2: DECISION TREE (built from scratch)
================================================================
Trains a Decision Tree on structured features from court cases.
Predicts verdict: 1=Convicted/Upheld  0=Acquitted/Dismissed
Uses ONLY NumPy — no sklearn
Saves model as decision_tree.pkl
================================================================
"""

import json, pickle, re, numpy as np
from collections import Counter

# ── Feature Extractor ────────────────────────────────────────────────────

CHARGE_SEVERITY = {
    "murder":10,"rape":10,"terrorism":10,"attempt to murder":9,
    "kidnapping":8,"dacoity":8,"drug trafficking":8,"robbery":7,
    "corruption":7,"extortion":7,"money laundering":7,"fraud":6,
    "bribery":6,"embezzlement":6,"assault":5,"cheating":5,
    "forgery":5,"theft":4,"defamation":3,
}

FEATURE_NAMES = [
    "num_charges","max_severity","avg_severity",
    "num_evidence","has_forensic","has_witness",
    "has_confession","has_documentary","num_sections",
    "cites_ipc","cites_crpc","court_level","case_type",
    "doc_length","prosecution_mentions","defense_mentions",
    "appeal_mentions","has_conviction_kw","has_acquittal_kw",
]

def extract_features(text):
    tl    = text.lower()
    words = tl.split()

    charges = [c for c in CHARGE_SEVERITY if c in tl]
    scores  = [CHARGE_SEVERITY[c] for c in charges]

    evidence_kw = ["forensic","witness","testimony","cctv","dna","fingerprint",
                   "confession","documentary","exhibit","affidavit","fir",
                   "postmortem","report","certificate"]
    evidence = [e for e in evidence_kw if e in tl]
    sections = re.findall(r'section\s+\d+[a-z]?', tl)

    court = 3 if "supreme court" in tl else 2 if "high court" in tl else \
            1 if "sessions" in tl else 0
    ctype = 0 if any(k in tl for k in ["ipc","crpc","fir","murder","rape","accused"]) else \
            2 if any(k in tl for k in ["constitution","fundamental right","writ"]) else \
            3 if any(k in tl for k in ["divorce","custody","matrimonial"]) else 1

    return [
        len(charges),
        max(scores) if scores else 0,
        float(np.mean(scores)) if scores else 0.0,
        len(evidence),
        int("forensic" in evidence or "dna" in evidence),
        int("witness" in evidence or "testimony" in evidence),
        int("confession" in evidence),
        int("exhibit" in evidence or "documentary" in evidence),
        len(sections),
        int(bool(re.search(r'\bipc\b|indian penal code', tl))),
        int(bool(re.search(r'\bcrpc\b|criminal procedure', tl))),
        court, ctype, len(words),
        len(re.findall(r'\b(?:prosecution|complainant|state)\b', tl)),
        len(re.findall(r'\b(?:defence|defense|accused|defendant)\b', tl)),
        len(re.findall(r'\b(?:appeal|appellant|revision)\b', tl)),
        int(bool(re.search(r'\b(?:convicted|guilty|sentenced|liable)\b', tl))),
        int(bool(re.search(r'\b(?:acquitted|not guilty|innocent|discharged)\b', tl))),
    ]

# ── Decision Node ────────────────────────────────────────────────────────

class DecisionNode:
    def __init__(self, feature=None, threshold=None,
                 left=None, right=None, value=None, counts=None):
        self.feature   = feature
        self.threshold = threshold
        self.left      = left
        self.right     = right
        self.value     = value
        self.counts    = counts

# ── Decision Tree ────────────────────────────────────────────────────────

class DecisionTree:
    """Decision Tree Classifier — built from scratch using NumPy."""

    def __init__(self, max_depth=8, min_samples_split=5, min_samples_leaf=3):
        self.max_depth         = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf  = min_samples_leaf
        self.root              = None
        self.feature_importances_ = None

    def _gini(self, y):
        n = len(y)
        if n == 0: return 0.0
        counts = np.bincount(y, minlength=2)
        return 1.0 - np.sum((counts / n) ** 2)

    def _best_split(self, X, y):
        best_gain, best_feat, best_thr = -1, None, None
        parent_gini = self._gini(y)
        n = len(y)
        for feat in range(X.shape[1]):
            for thr in np.unique(X[:, feat]):
                lm = X[:, feat] <= thr
                rm = ~lm
                nl, nr = lm.sum(), rm.sum()
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue
                gain = parent_gini - (nl/n)*self._gini(y[lm]) - (nr/n)*self._gini(y[rm])
                if gain > best_gain:
                    best_gain, best_feat, best_thr = gain, feat, thr
        return best_feat, best_thr, best_gain

    def _build(self, X, y, depth=0):
        counts = np.bincount(y, minlength=2)
        value  = int(np.argmax(counts))
        if depth >= self.max_depth or len(y) < self.min_samples_split or self._gini(y) == 0:
            return DecisionNode(value=value, counts=counts)
        feat, thr, gain = self._best_split(X, y)
        if feat is None or gain <= 0:
            return DecisionNode(value=value, counts=counts)
        self.feature_importances_[feat] += gain * len(y)
        lm = X[:, feat] <= thr
        return DecisionNode(
            feature=feat, threshold=thr, value=value, counts=counts,
            left=self._build(X[lm], y[lm], depth+1),
            right=self._build(X[~lm], y[~lm], depth+1),
        )

    def fit(self, X, y):
        self.feature_importances_ = np.zeros(X.shape[1])
        self.root = self._build(X, y)
        total = self.feature_importances_.sum()
        if total > 0: self.feature_importances_ /= total
        return self

    def _walk(self, x, node):
        if node.feature is None: return node.value, node.counts
        return self._walk(x, node.left if x[node.feature] <= node.threshold else node.right)

    def predict(self, X):
        return np.array([self._walk(x, self.root)[0] for x in X])

    def predict_proba(self, X):
        out = []
        for x in X:
            _, c = self._walk(x, self.root)
            t = c.sum()
            out.append(c / t if t > 0 else c)
        return np.array(out)

    def _depth(self, node):
        if node is None or node.feature is None: return 0
        return 1 + max(self._depth(node.left), self._depth(node.right))

    @property
    def depth(self): return self._depth(self.root)

    def save(self, path):
        with open(path, "wb") as f: pickle.dump(self, f)
        print(f"[✓] Decision Tree saved → {path}")

    @staticmethod
    def load(path):
        with open(path, "rb") as f: return pickle.load(f)

# ── Helpers ──────────────────────────────────────────────────────────────

def load_data(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    X, y = [], []
    for item in data:
        text  = item.get("text", "")
        label = item.get("label", 0)
        if isinstance(label, list): label = 1 if any(l>0 for l in label) else 0
        X.append(extract_features(text))
        y.append(int(bool(label)))
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)

def accuracy(yt, yp): return (yt == yp).mean()

def report(yt, yp):
    r = {}
    for cls in [0,1]:
        tp = ((yp==cls)&(yt==cls)).sum()
        fp = ((yp==cls)&(yt!=cls)).sum()
        fn = ((yp!=cls)&(yt==cls)).sum()
        p = tp/(tp+fp) if tp+fp>0 else 0
        r_ = tp/(tp+fn) if tp+fn>0 else 0
        f1 = 2*p*r_/(p+r_) if p+r_>0 else 0
        r[cls] = {"P": p, "R": r_, "F1": f1}
    return r

def predict_case(text, tree):
    """Predict verdict for a single court case text."""
    X     = np.array([extract_features(text)], dtype=np.float32)
    label = tree.predict(X)[0]
    proba = tree.predict_proba(X)[0]
    conf  = proba[label] * 100
    verdict = "CONVICTED / APPEAL UPHELD" if label == 1 else "ACQUITTED / APPEAL DISMISSED"

    top_idx   = np.argsort(tree.feature_importances_)[::-1][:5]
    top_feats = [(FEATURE_NAMES[i], float(X[0][i]), float(tree.feature_importances_[i]))
                 for i in top_idx]

    print(f"\n{'='*55}")
    print(f"  DECISION TREE VERDICT")
    print(f"{'='*55}")
    print(f"  Verdict    : {verdict}")
    print(f"  Confidence : {conf:.1f}%")
    print(f"  Probabilities → Acquitted: {proba[0]*100:.1f}%  Convicted: {proba[1]*100:.1f}%")
    print(f"\n  Top Contributing Features:")
    for name, val, imp in top_feats:
        bar = "█" * int(imp * 40)
        print(f"    {name:<22} = {val:5.1f}  {bar} ({imp:.3f})")
    print(f"{'='*55}")
    return {"verdict": verdict, "confidence": conf, "label": int(label), "proba": proba.tolist()}

# ── Main ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("="*55)
    print("  AI JUDGE — PHASE 2: DECISION TREE")
    print("="*55 + "\n")

    print("[→] Loading data...")
    X_train, y_train = load_data("train_data.json")
    X_test,  y_test  = load_data("test_data.json")
    print(f"[✓] Train: {X_train.shape}  Test: {X_test.shape}")
    print(f"[✓] Label dist — Train: {Counter(y_train.tolist())}")

    print("\n[→] Training Decision Tree (from scratch)...")
    tree = DecisionTree(max_depth=8, min_samples_split=5, min_samples_leaf=3)
    tree.fit(X_train, y_train)
    print(f"[✓] Tree built | depth = {tree.depth}")

    train_acc = accuracy(y_train, tree.predict(X_train))
    test_acc  = accuracy(y_test,  tree.predict(X_test))
    r = report(y_test, tree.predict(X_test))

    print(f"\n{'='*55}")
    print(f"  RESULTS")
    print(f"{'='*55}")
    print(f"  Train Accuracy : {train_acc*100:.2f}%")
    print(f"  Test  Accuracy : {test_acc*100:.2f}%")
    print(f"  Acquitted (0)  → P={r[0]['P']:.2f}  R={r[0]['R']:.2f}  F1={r[0]['F1']:.2f}")
    print(f"  Convicted (1)  → P={r[1]['P']:.2f}  R={r[1]['R']:.2f}  F1={r[1]['F1']:.2f}")

    print(f"\n  Top 5 Important Features:")
    for i in np.argsort(tree.feature_importances_)[::-1][:5]:
        bar = "█" * int(tree.feature_importances_[i] * 40)
        print(f"    {FEATURE_NAMES[i]:<22}  {bar}  {tree.feature_importances_[i]:.3f}")

    tree.save("decision_tree.pkl")

    # ── Sample predictions ────────────────────────────────────────
    print("\n" + "="*55)
    print("  SAMPLE CASE PREDICTIONS")
    print("="*55)

    cases = [
        ("Murder — strong evidence",
         "The accused was convicted under Section 302 IPC. DNA forensic evidence confirmed guilt beyond doubt. Eyewitness testimony was consistent. The High Court upheld the conviction."),
        ("Acquittal — weak evidence",
         "The accused was acquitted. The prosecution failed to prove the case beyond reasonable doubt. The eyewitness testimony was contradictory. No forensic evidence was produced."),
        ("Appeal dismissed",
         "The Supreme Court dismissed the appeal. The conviction under Section 376 IPC was upheld. Victim testimony was credible and corroborated by medical evidence and Section 164 CrPC statement."),
    ]

    for name, text in cases:
        print(f"\n  [{name}]")
        r = predict_case(text, tree)
        print(f"  → {r['verdict']}  ({r['confidence']:.1f}% confident)")

    print("\n[✓] Phase 2 complete!")
    print("[→] Next: python logistic_regression.py")