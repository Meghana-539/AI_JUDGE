"""
generate_text.py — Fixed version
- Stops at EOS token (no more <pad> spam)
- Top-k + temperature sampling
- Filters special tokens from output
"""
import torch
import torch.nn.functional as F
from tokenizers import ByteLevelBPETokenizer
from mini_gpt import MiniGPT

VOCAB_SIZE = 5000
MAX_LEN    = 128

tokenizer = ByteLevelBPETokenizer(
    "tokenizer/vocab.json",
    "tokenizer/merges.txt"
)

# Get special token IDs
PAD_ID = tokenizer.token_to_id("<pad>") or 0
BOS_ID = tokenizer.token_to_id("<bos>") or 1
EOS_ID = tokenizer.token_to_id("<eos>") or 2

model = MiniGPT(VOCAB_SIZE)
model.load_state_dict(torch.load("legal_llm.pt", map_location="cpu"))
model.eval()

STOP_IDS = {PAD_ID, EOS_ID}  # stop generation at these tokens

def generate(prompt, max_new_tokens=100, temperature=0.8, top_k=40, repetition_penalty=1.3):
    ids = tokenizer.encode(prompt).ids
    ids = [min(i, VOCAB_SIZE - 1) for i in ids]
    ids = ids[:MAX_LEN - max_new_tokens - 1]

    input_ids = torch.tensor([ids])

    with torch.no_grad():
        for _ in range(max_new_tokens):
            context = input_ids[:, -(MAX_LEN - 1):]
            out     = model(context)
            logits  = out[0, -1, :].clone() / temperature

            # Repetition penalty
            for tid in set(input_ids[0].tolist()[-60:]):
                if 0 <= tid < VOCAB_SIZE:
                    logits[tid] = logits[tid] / repetition_penalty if logits[tid] > 0 \
                                  else logits[tid] * repetition_penalty

            # Block pad and bos from being generated
            logits[PAD_ID] = float('-inf')
            logits[BOS_ID] = float('-inf')

            # Top-k filter
            top_vals, _ = torch.topk(logits, min(top_k, VOCAB_SIZE))
            logits[logits < top_vals[-1]] = float('-inf')

            probs      = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).unsqueeze(0)
            tid        = next_token.item()

            # Stop at EOS or PAD
            if tid in STOP_IDS:
                break

            input_ids = torch.cat([input_ids, next_token], dim=1)

    # Decode and clean output
    all_ids = input_ids[0].tolist()
    # Remove special tokens from decoded output
    text = tokenizer.decode(all_ids)
    for tok in ["<pad>", "<bos>", "<eos>"]:
        text = text.replace(tok, "")
    text = " ".join(text.split())  # normalize spaces
    return text


if __name__ == "__main__":
    prompts = [
        "The court held that the accused",
        "The accused was found guilty of murder under Section 302",
        "Based on the evidence presented the prosecution",
        "The appeal is hereby dismissed because",
        "The eyewitness testimony was consistent and",
    ]

    print("\n" + "="*60)
    print("  AI JUDGE — TEXT GENERATION")
    print("="*60)

    for i, prompt in enumerate(prompts, 1):
        print(f"\n── Case {i} ──")
        print(f"Output:\n{generate(prompt)}\n")

    print("\n" + "="*60)
    print("  INTERACTIVE MODE  (quit to exit)")
    print("="*60)

    while True:
        try:
            prompt = input("\nEnter prompt: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt or prompt.lower() in {"quit","exit","q"}:
            break
        print(f"\nGenerated:\n{generate(prompt)}")
