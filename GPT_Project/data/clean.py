import re
from pathlib import Path

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def clean_text(text: str) -> str:
    # Remove wiki section headers (= = Title = =)
    text = re.sub(r'=+\s.*?\s=+', '', text)
    # Normalize whitespace
    text = re.sub(r'[ \t]+', ' ', text)
    # Remove lines that are empty or just whitespace
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if len(line) > 5]
    return '\n'.join(lines)

for split in ['train', 'val']:
    candidates = list(RAW_DIR.glob(f'*{split}*'))
    if not candidates:
        print(f"WARNING: no file found for split '{split}' in {RAW_DIR}")
        continue
    src = candidates[0]
    print(f"Processing {src.name} ...")
    out_path = PROCESSED_DIR / f"{split}.txt"
    raw_lines = 0
    clean_lines = 0
    # Stream line by line so large raw files don't need to fit in memory
    with open(src, encoding='utf-8', errors='ignore') as f_in, \
         open(out_path, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            raw_lines += 1
            cleaned = clean_text(line)
            if cleaned:
                f_out.write(cleaned + '\n')
                clean_lines += 1
    print(f"  {raw_lines:,} lines → {clean_lines:,} lines saved to {out_path}")

print("Done.")