from datasets import load_dataset

print("Downloading dataset...")

dataset = load_dataset("coastalcph/lex_glue", "scotus")

print(dataset)

print("\nFirst Training Example:\n")
print(dataset["train"][0])