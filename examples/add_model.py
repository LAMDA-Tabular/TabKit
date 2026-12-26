"""Register a cached numerical network for two tasks and run it offline on CPU."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import tabkit as tk
from examples.similarity.tabkit_similarity import SimilarityConfig, SimilarityModel, register


def main():
    register()
    # A published model would supply these files.
    with TemporaryDirectory() as weights:
        x = torch.tensor([[1., 0.], [0., 1.], [1., 0.2], [0.2, 1.]])
        query = torch.tensor([[0.8, 0.1]], requires_grad=True)
        targets = {"classification": ["A", "B", "A", "B"], "regression": [10., 30., 12., 28.]}
        for task, y in targets.items():
            SimilarityModel(SimilarityConfig(task=task)).save_pretrained(Path(weights) / task)
            model = tk.AutoModel.from_name("Similarity", task=task, device="cpu", weights=weights)
            model.fit(x, y)
            print(task, model.predict(query.detach()))
            scores = model.predict_tensor(query).scores
            print("Query gradient", torch.autograd.grad(scores.flatten()[0], query)[0])


if __name__ == "__main__":
    main()
