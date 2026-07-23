from tokenizers import ByteLevelBPETokenizer
import json

texts = []

with open("train_data.json","r",encoding="utf-8") as f:
    data = json.load(f)

for item in data:
    texts.append(item["text"])

with open("corpus.txt","w",encoding="utf-8") as f:
    for t in texts:
        f.write(t+"\n")

tokenizer = ByteLevelBPETokenizer()

tokenizer.train(
    files=["corpus.txt"],
    vocab_size=5000,
    min_frequency=2,
    special_tokens=["<pad>","<bos>","<eos>"]
)

tokenizer.save_model("tokenizer")

print("Tokenizer trained!")