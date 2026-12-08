import yaml
import torch
import argparse
from torch.utils.data import DataLoader
import os

from model.gpt import GPT
from training.dataset import GPTDataset
from training.trainer import Trainer
from utils.checkpoint import load_checkpoint


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/small.yaml")
    args = parser.parse_args()

    config = load_config(args.config)

    # dataset
    train_dataset = GPTDataset("data/processed/train_ids.npy", config["block_size"])
    val_dataset = GPTDataset("data/processed/val_ids.npy", config["block_size"])
    # GPTDataset already samples a random window per item, so shuffling
    # only costs memory (a permutation of every token index).
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"]
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"]
    )

    # model
    model = GPT(config)

    # trainer
    trainer = Trainer(model, train_loader, val_loader, config)

    # checkpoint loading
    start_step = 0
    ckpt_path = "experiments/checkpoints/last.pt"

    if os.path.exists(ckpt_path):
        print("Loading checkpoint...")
        start_step = load_checkpoint(
            trainer.model,
            trainer.optimizer,
            ckpt_path,
            config["device"]
        )

        # the checkpointed step has already been applied
        if start_step > 0:
            start_step += 1

    # train
    trainer.train(start_step)


if __name__ == "__main__":
    main()