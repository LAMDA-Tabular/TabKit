"""Fine-tune on a local sklearn dataset and evaluate once on held-out rows."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_diabetes, load_wine
from sklearn.model_selection import train_test_split

import tabkit as tk
from examples.training._tracking import tracking_arguments, tracking_options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Kumo-Small")
    parser.add_argument(
        "--task", choices=("classification", "regression"), default="classification"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--optim", "--optimizer", choices=tk.list_optimizers(), default="adamw")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-rows", type=int, default=256)
    parser.add_argument("--output", type=Path, help="Optional save_pretrained directory")
    tracking_arguments(parser, enabled=False)
    args = parser.parse_args()
    classification = args.task == "classification"
    factory = (
        tk.AutoModelForTabClassification if classification else tk.AutoModelForTabRegression
    )
    if classification:
        x, y = load_wine(return_X_y=True, as_frame=True)
    else:
        x, y = load_diabetes(return_X_y=True, as_frame=True, scaled=False)

    def split(x, y, fraction):
        return train_test_split(
            x, y, test_size=fraction, random_state=42, stratify=y if classification else None
        )

    x, test_x, y, test_y = split(x, y, 0.2)
    x, val_x, y, val_y = split(x, y, 0.25)
    torch.manual_seed(42)
    head = factory.from_native_checkpoint(args.model, device=args.device)
    training = tk.TrainingArguments(
        epochs=args.epochs, optim=args.optim, learning_rate=args.lr, load_best_model_at_end=True,
        output_dir=args.output or "results/finetune",
        **tracking_options(args, stage="finetune", metric="accuracy" if classification else "rmse"),
    )
    result = head.finetune(
        x, y, max_rows=args.max_rows, validation_data=(val_x, val_y), seed=42, training_args=training,
    )
    print(result)
    with torch.no_grad():
        prediction = head.predict(tk.TabTask(x, y, test_x))
    if classification:
        score = np.mean(prediction.labels == test_y.to_numpy())
    else:
        point = prediction if isinstance(prediction, np.ndarray) else prediction.mean
        score = np.sqrt(np.mean((point - test_y.to_numpy()) ** 2))
    print(f"Test {result.metric} = {score:.4f}")
    if args.output:
        head.save_pretrained(args.output)


if __name__ == "__main__":
    main()
