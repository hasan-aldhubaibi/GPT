# GPT
Development of a GPT-Style Language Model From Scratch Using PyTorch

## Quickstart (CPU)

Tested on a 2-core, 8 GB RAM CPU-only Linux VM with Python 3.10. Run everything from `GPT_Project/`:

```bash
cd GPT_Project

# 1. Environment (CPU PyTorch + the packages the code imports)
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy pyyaml tokenizers datasets matplotlib pytest

# 2. Tests
python -m pytest tests -q

# 3. Data: TinyStories subset (200k train stories, full validation set) -> clean -> BPE tokenizer + token ids
python data/download.py --max_train_stories 200000
python data/clean.py
python data/encode.py

# 4. Train a tiny model on CPU (4 layers, d_model 128, block_size 128, 4000 iters, ~35 min)
python -m training.train --config configs/cpu_tiny.yaml

# 5. Generate stories from experiments/checkpoints/best.pt
python -m inference.generate --config configs/cpu_tiny.yaml --num_samples 3 --seed 0
```

Notes:
- Drop `--max_train_stories` to use the full dataset (~1.9 GB of text); this needs more RAM and time.
- Training resumes from `experiments/checkpoints/last.pt` if it exists. Delete `experiments/` to start fresh.
- Loss is logged to `experiments/logs/train_loss.csv`; samples are saved to `experiments/generations/sample.txt`.
- The tokenizer lowercases text, so generated stories are lowercase.
