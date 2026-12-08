from datasets import load_dataset
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument(
    "--max_train_stories",
    type=int,
    default=None,
    help="Keep only the first N training stories (useful on CPU)."
)
args = parser.parse_args()

os.makedirs("data/raw", exist_ok=True)

print("Downloading TinyStories dataset...")

dataset = load_dataset("roneneldan/TinyStories")

print("Dataset downloaded!")

train_split = dataset["train"]

if args.max_train_stories is not None:
    train_split = train_split.select(
        range(min(args.max_train_stories, len(train_split)))
    )

train_texts = train_split["text"]
val_texts = dataset["validation"]["text"]

print("Saving training file...")

with open("data/raw/train.txt", "w", encoding="utf-8") as f:
    for i, story in enumerate(train_texts):
        f.write(story + "\n")

        if i % 10000 == 0:
            print(f"Saved {i} training stories...")

print("Saving validation file...")

with open("data/raw/val.txt", "w", encoding="utf-8") as f:
    for i, story in enumerate(val_texts):
        f.write(story + "\n")

        if i % 1000 == 0:
            print(f"Saved {i} validation stories...")

print("Done!")