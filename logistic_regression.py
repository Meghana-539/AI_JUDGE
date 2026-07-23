"""
================================================================
AI JUDGE — PHASE 3: LOGISTIC REGRESSION (built from scratch)
================================================================
- Trains Logistic Regression using gradient descent (NumPy only)
- Predicts verdict probability: P(Convicted), P(Acquitted)
- TF-IDF vectorizer built from scratch
- Saves model as logistic_regression.pkl
================================================================
"""

import json, pickle, re, math, numpy as np
from collections import Counter

# ── TF-IDF Vectorizer (from scratch) ────────────────────────────────────

class TFIDFVectorizer:
    """
    TF-IDF Vectorizer built from scratch.
    TF  = term frequency in document
    IDF = log(total_docs / docs_containing_term)
    """

    def __init__(self, max_features=500, min_df=2):
        self.max_features = max_features
        self.min_df       = min_df
        self.vocab        = {}       # word → index
        self.idf          = {}       # word → idf score

    def _tokenize(self, text):
        text = text.lower()
        text = re.sub(r'[^a-z\s]', ' ', text)
        return [w for w in text.split() if len(w) > 2]

    def fit(self, texts):
        N = len(texts)
        # Count document frequency for each word
        df = Counter()
        for text in texts:
            words = set(self._tokenize(text))
            df.update(words)

        # Filter by min_df and pick top max_features by df
        filtered = {w: c for w, c in df.items() if c >= self.min_df}
        top_words = sorted(filtered, key=lambda w: filtered[w], reverse=True)
        top_words = top_words[:self.max_features]

        self.vocab = {w: i for i, w in enumerate(top_words)}

        # Compute IDF for each word in vocab
        self.idf = {}
        for word in self.vocab:
            self.idf[word] = math.log((N + 1) / (df[word] + 1)) + 1.0

        return self

    def transform(self, texts):
        X = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for i, text in enumerate(texts):
            words  = self._tokenize(text)
            tf_raw = Counter(words)
            total  = len(words) if words else 1
            for word, idx in self.vocab.items():
                if word in tf_raw:
                    tf          = tf_raw[word] / total
                    X[i, idx]   = tf * self.idf[word]
        # L2 normalize each row
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return X / norms

    def fit_transform(self, texts):
        return self.fit(texts).transform(texts)


# ── Logistic Regression (from scratch) ──────────────────────────────────

class LogisticRegression:
    """
    Binary Logistic Regression trained with gradient descent.
    Built entirely from scratch using NumPy.
    """

    def __init__(self, lr=0.1, epochs=500, lambda_reg=0.01):
        self.lr         = lr          # learning rate
        self.epochs     = epochs      # training steps
        self.lambda_reg = lambda_reg  # L2 regularization
        self.weights    = None
        self.bias       = 0.0
        self.losses     = []

    def _sigmoid(self, z):
        # Numerically stable sigmoid
        return np.where(z >= 0,
                        1 / (1 + np.exp(-z)),
                        np.exp(z) / (1 + np.exp(z)))

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias    = 0.0

        for epoch in range(self.epochs):
            # Forward pass
            z    = X @ self.weights + self.bias
            pred = self._sigmoid(z)

            # Binary cross-entropy loss with L2 regularization
            eps  = 1e-8
            loss = -np.mean(y * np.log(pred + eps) + (1 - y) * np.log(1 - pred + eps))
            loss += (self.lambda_reg / 2) * np.sum(self.weights ** 2)
            self.losses.append(loss)

            # Gradients
            error    = pred - y
            dw       = (X.T @ error) / n_samples + self.lambda_reg * self.weights
            db       = error.mean()

            # Update weights
            self.weights -= self.lr * dw
            self.bias    -= self.lr * db

            if (epoch + 1) % 100 == 0:
                acc = ((pred >= 0.5).astype(int) == y).mean()
                print(f"  Epoch {epoch+1:4d} | loss={loss:.4f} | acc={acc*100:.1f}%")

        return self

    def predict_proba(self, X):
        z     = X @ self.weights + self.bias
        prob1 = self._sigmoid(z)
        return np.column_stack([1 - prob1, prob1])   # [P(0), P(1)]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"[✓] Logistic Regression saved → {path}")

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


# ── Helpers ──────────────────────────────────────────────────────────────

def load_texts_labels(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    texts, labels = [], []
    for item in data:
        texts.append(item.get("text", ""))
        lbl = item.get("label", 0)
        if isinstance(lbl, list): lbl = 1 if any(l > 0 for l in lbl) else 0
        labels.append(int(bool(lbl)))
    return texts, np.array(labels, dtype=np.int32)

def accuracy(yt, yp): return (yt == yp).mean()

def full_report(yt, yp):
    r = {}
    for cls in [0, 1]:
        tp = ((yp==cls)&(yt==cls)).sum()
        fp = ((yp==cls)&(yt!=cls)).sum()
        fn = ((yp!=cls)&(yt==cls)).sum()
        p  = tp/(tp+fp) if tp+fp > 0 else 0
        r_ = tp/(tp+fn) if tp+fn > 0 else 0
        f1 = 2*p*r_/(p+r_) if p+r_ > 0 else 0
        r[cls] = {"P": p, "R": r_, "F1": f1}
    return r

def predict_case(text, vectorizer, model):
    """Predict verdict + confidence for a single case."""
    X     = vectorizer.transform([text])
    label = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    conf  = proba[label] * 100

    verdict = "CONVICTED / APPEAL UPHELD" if label == 1 else "ACQUITTED / APPEAL DISMISSED"

    # Top words that influenced this prediction
    word_weights = {}
    tokens = re.findall(r'\b[a-z]{3,}\b', text.lower())
    for word in set(tokens):
        if word in vectorizer.vocab:
            idx = vectorizer.vocab[word]
            word_weights[word] = abs(model.weights[idx]) * X[0, idx]

    top_words = sorted(word_weights.items(), key=lambda x: x[1], reverse=True)[:5]

    print(f"\n{'='*55}")
    print(f"  LOGISTIC REGRESSION VERDICT")
    print(f"{'='*55}")
    print(f"  Verdict       : {verdict}")
    print(f"  Confidence    : {conf:.1f}%")
    print(f"  P(Acquitted)  : {proba[0]*100:.1f}%")
    print(f"  P(Convicted)  : {proba[1]*100:.1f}%")
    print(f"\n  Top influential words:")
    for word, score in top_words:
        bar = "█" * min(int(score * 200), 20)
        print(f"    {word:<20} {bar} {score:.4f}")
    print(f"{'='*55}")

    return {"verdict": verdict, "confidence": conf,
            "label": int(label), "proba": proba.tolist(),
            "top_words": top_words}


# ── Main ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("="*55)
    print("  AI JUDGE — PHASE 3: LOGISTIC REGRESSION")
    print("="*55 + "\n")

    # Load data
    print("[→] Loading data...")
    train_texts, y_train = load_texts_labels("train_data.json")
    test_texts,  y_test  = load_texts_labels("test_data.json")
    print(f"[✓] Train: {len(train_texts)}  Test: {len(test_texts)}")

    # TF-IDF
    print("\n[→] Building TF-IDF vectors (from scratch)...")
    vectorizer = TFIDFVectorizer(max_features=500, min_df=1)
    X_train    = vectorizer.fit_transform(train_texts)
    X_test     = vectorizer.transform(test_texts)
    print(f"[✓] Vocab size: {len(vectorizer.vocab)}")
    print(f"[✓] X_train: {X_train.shape}  X_test: {X_test.shape}")

    # Train
    print("\n[→] Training Logistic Regression (from scratch)...")
    lr_model = LogisticRegression(lr=0.5, epochs=500, lambda_reg=0.01)
    lr_model.fit(X_train, y_train)

    # Evaluate
    train_acc = accuracy(y_train, lr_model.predict(X_train))
    test_acc  = accuracy(y_test,  lr_model.predict(X_test))
    r = full_report(y_test, lr_model.predict(X_test))

    print(f"\n{'='*55}")
    print(f"  RESULTS")
    print(f"{'='*55}")
    print(f"  Train Accuracy : {train_acc*100:.2f}%")
    print(f"  Test  Accuracy : {test_acc*100:.2f}%")
    print(f"  Acquitted (0)  → P={r[0]['P']:.2f}  R={r[0]['R']:.2f}  F1={r[0]['F1']:.2f}")
    print(f"  Convicted (1)  → P={r[1]['P']:.2f}  R={r[1]['R']:.2f}  F1={r[1]['F1']:.2f}")

    # Top weighted words
    top_pos = np.argsort(lr_model.weights)[::-1][:8]
    top_neg = np.argsort(lr_model.weights)[:8]
    idx2word = {v: k for k, v in vectorizer.vocab.items()}

    print(f"\n  Words → CONVICTED  (positive weights):")
    for i in top_pos:
        bar = "█" * int(lr_model.weights[i] * 5)
        print(f"    {idx2word.get(i,'?'):<22} {bar} {lr_model.weights[i]:+.3f}")

    print(f"\n  Words → ACQUITTED  (negative weights):")
    for i in top_neg:
        bar = "█" * int(abs(lr_model.weights[i]) * 5)
        print(f"    {idx2word.get(i,'?'):<22} {bar} {lr_model.weights[i]:+.3f}")

    # Save both vectorizer and model
    with open("logistic_regression.pkl", "wb") as f:
        pickle.dump({"model": lr_model, "vectorizer": vectorizer}, f)
    print(f"\n[✓] Saved → logistic_regression.pkl")

    # Sample predictions
    print("\n" + "="*55)
    print("  SAMPLE CASE PREDICTIONS")
    print("="*55)

    cases = [
        ("Murder — strong evidence",
         "The accused was convicted under Section 302 IPC for murder. DNA forensic evidence confirmed guilt. Eyewitness testimony was consistent. The High Court upheld the conviction and sentenced the accused to life imprisonment."),
        ("Acquittal — weak evidence",
         "The accused was acquitted. The prosecution failed to prove the case beyond reasonable doubt. The eyewitness testimony was contradictory. No forensic evidence was produced before the court."),
        ("Bail rejected",
         "The bail application was rejected. The accused was charged with murder under Section 302 IPC. The court found the nature of the offence was serious and there was likelihood of tampering with evidence."),
    ]

    for name, text in cases:
        print(f"\n  [{name}]")
        result = predict_case(text, vectorizer, lr_model)
        print(f"  → {result['verdict']}  ({result['confidence']:.1f}% confident)")

    print("\n[✓] Phase 3 complete!")
    print("[→] Next: python ensemble.py")