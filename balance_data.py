import json, random
random.seed(42)

print("Loading data...")
with open('train_data.json', encoding='utf-8') as f:
    train = json.load(f)
with open('validation_data.json', encoding='utf-8') as f:
    val = json.load(f)
with open('test_data.json', encoding='utf-8') as f:
    test = json.load(f)

all_data = train + val + test
print(f"Total loaded: {len(all_data)}")

convicted = [s for s in all_data if s['label'] == 1]
acquitted = [s for s in all_data if s['label'] == 0]
print(f"Before — Convicted: {len(convicted)} | Acquitted: {len(acquitted)}")

max_conv  = min(len(convicted), len(acquitted) * 2)
convicted = random.sample(convicted, max_conv)
all_bal   = convicted + acquitted
random.shuffle(all_bal)

print(f"After  — Convicted: {len(convicted)} | Acquitted: {len(acquitted)}")
print(f"Total balanced: {len(all_bal)}")

n  = len(all_bal)
tr = all_bal[:int(n*0.8)]
va = all_bal[int(n*0.8):int(n*0.9)]
te = all_bal[int(n*0.9):]

with open('train_data.json', 'w', encoding='utf-8') as f:
    json.dump(tr, f, indent=2, ensure_ascii=False)
with open('validation_data.json', 'w', encoding='utf-8') as f:
    json.dump(va, f, indent=2, ensure_ascii=False)
with open('test_data.json', 'w', encoding='utf-8') as f:
    json.dump(te, f, indent=2, ensure_ascii=False)

print(f"Train: {len(tr)} | Val: {len(va)} | Test: {len(te)}")
print("DONE! Now run: python train_tokenizer.py")