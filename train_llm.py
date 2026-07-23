"""
================================================================
AI JUDGE — train_llm.py
================================================================
Trains MiniGPT causal decoder on Indian legal corpus.
Filters to criminal cases only for better LLM quality.
================================================================
"""

import json
import math
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tokenizers import ByteLevelBPETokenizer

from mini_gpt import MiniGPT

# ── Config ────────────────────────────────────────────────────
TOKENIZER_DIR = "tokenizer"
TRAIN_FILE    = "train_data.json"
MODEL_OUT     = "legal_llm.pt"
VOCAB_SIZE    = 5000
MAX_LEN       = 128
EMBED_DIM     = 256
HEADS         = 8
LAYERS        = 4
DROPOUT       = 0.1
BATCH_SIZE    = 4
EPOCHS        = 50
LR            = 3e-4
EVAL_EVERY    = 10

# ── Criminal case filter ──────────────────────────────────────
CRIMINAL_KW = [
    'accused', 'ipc', 'convicted', 'acquitted', 'murder',
    'rape', 'section 302', 'section 376', 'section 307',
    'bail', 'imprisonment', 'crpc', 'fir', 'criminal',
    'offence', 'prosecution', 'sentence', 'guilty',
    'Sessions Court', 'High Court', 'Supreme Court',
    'appellant', 'petitioner', 'respondent', 'judgment',
    'evidence', 'witness', 'forensic', 'conviction'
]

def is_criminal(text):
    """Return True if text is a criminal law case."""
    tl = text.lower()
    return sum(1 for k in CRIMINAL_KW if k.lower() in tl) >= 2

# ── Dataset ───────────────────────────────────────────────────
class LegalDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len, vocab_size):
        self.samples    = []
        self.max_len    = max_len
        self.vocab_size = vocab_size
        pad_id = tokenizer.token_to_id("<pad>") or 0

        for text in texts:
            enc = tokenizer.encode(text)
            ids = [min(i, vocab_size - 1) for i in enc.ids]
            # Need at least 2 tokens for input→target
            if len(ids) < 2:
                continue
            # Truncate / pad to max_len
            ids = ids[:max_len]
            if len(ids) < max_len:
                ids = ids + [pad_id] * (max_len - len(ids))
            self.samples.append(ids)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ids = torch.tensor(self.samples[idx], dtype=torch.long)
        return ids[:-1], ids[1:]   # input, target (shifted by 1)


# ── Main ──────────────────────────────────────────────────────
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on: {device}")

    # Load tokenizer
    tokenizer = ByteLevelBPETokenizer(
        f"{TOKENIZER_DIR}/vocab.json",
        f"{TOKENIZER_DIR}/merges.txt"
    )
    pad_id = tokenizer.token_to_id("<pad>") or 0

    # Load dataset
    with open(TRAIN_FILE, encoding="utf-8") as f:
        raw = json.load(f)

    # ── FILTER: criminal cases only for better LLM quality ────
    all_texts = [d["text"] for d in raw if isinstance(d.get("text"), str)]

    criminal_texts = [t for t in all_texts if is_criminal(t)]
    other_texts    = [t for t in all_texts if not is_criminal(t)]

    print(f"Total samples    : {len(all_texts)}")
    print(f"Criminal cases   : {len(criminal_texts)}  ← used for LLM")
    print(f"Non-criminal     : {len(other_texts)}   ← filtered out")

    # Use criminal cases; fall back to all if too few
    if len(criminal_texts) >= 30:
        train_texts = criminal_texts
        print(f"[✓] Training LLM on {len(train_texts)} criminal cases only")
    else:
        train_texts = all_texts
        print(f"[!] Too few criminal cases — using all {len(train_texts)} samples")

    print(f"Dataset size     : {len(train_texts)} samples")
    print(f"Epochs           : {EPOCHS}\n")

    dataset = LegalDataset(train_texts, tokenizer, MAX_LEN, VOCAB_SIZE)
    if len(dataset) == 0:
        print("[!] No valid samples after tokenization. Check your train_data.json.")
        exit(1)

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    # Model
    model = MiniGPT(
        vocab_size = VOCAB_SIZE,
        embed_dim  = EMBED_DIM,
        heads      = HEADS,
        layers     = LAYERS,
        max_len    = MAX_LEN,
        dropout    = DROPOUT,
    ).to(device)

    # Loss — ignore padding tokens
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_loss = float("inf")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        batches    = 0

        from tqdm import tqdm
        pbar = tqdm(loader, desc=f"Epoch {epoch:2d}", leave=True)

        for x, y in pbar:
            x, y = x.to(device), y.to(device)

            logits = model(x)                   # (B, T, V)
            loss   = criterion(
                logits.reshape(-1, VOCAB_SIZE),
                y.reshape(-1)
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            batches    += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = total_loss / max(batches, 1)

        # Save best model
        if (epoch + 1) % EVAL_EVERY == 0:
            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save(model.state_dict(), MODEL_OUT)
                print(f"\n  Epoch {epoch+1} | avg_loss={avg_loss:.4f} | best={best_loss:.4f} ✓ saved")
            else:
                print(f"\n  Epoch {epoch+1} | avg_loss={avg_loss:.4f} | best={best_loss:.4f}")

    # Always save final model
    torch.save(model.state_dict(), MODEL_OUT)
    print(f"\nBest loss  : {best_loss:.4f}")
    print(f"Model saved: {MODEL_OUT}")
    print("\nNEXT: python decision_tree.py")