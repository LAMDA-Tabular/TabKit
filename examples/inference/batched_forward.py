"""Run a PyTorch classification head on independent tables and read query embeddings."""

import argparse

import torch
from sklearn.datasets import load_iris, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import tabkit as tk


def make_task(dataset):
    x, y = dataset(return_X_y=True)
    x_train, x_test, y_train, _ = train_test_split(x, y, stratify=y, random_state=42)
    # This low-level forward takes a single view. Scale each table using its own support.
    scaler = StandardScaler().fit(x_train)
    return tk.TabTask(scaler.transform(x_train), y_train, scaler.transform(x_test))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Kumo-Small")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    tasks = {"iris": make_task(load_iris), "wine": make_task(load_wine)}
    batch = tk.TabBatch.from_tasks(tasks.values(), task="classification")
    head = tk.AutoModelForTabClassification.from_native_checkpoint(
        args.model, device=args.device
    )
    with torch.no_grad():
        outputs = head.forward_batch(
            batch, return_dict=True, output_row_embeddings=True, output_hidden_states=True
        )

    # Raw heads can reserve extra class slots. Use predict_proba for class-aligned probabilities.
    for name, output in zip(tasks, outputs, strict=True):
        print(f"{name}: raw {output.kind} {tuple(output.scores.shape)}, classes={output.classes}")
        print(f"  Query embeddings {tuple(output.row_embeddings.shape)}")
        print(f"  ICL layers {len(output.row_hidden_states)}")


if __name__ == "__main__":
    main()
