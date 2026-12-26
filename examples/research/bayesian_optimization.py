"""Minimize an unknown loss by evaluating one candidate per round."""

import argparse

import numpy as np

import tabkit as tk


def evaluate(x):
    # Replace this synthetic loss with the experiment you want to minimize.
    return (x[:, 0] - 0.3) ** 2 + (x[:, 1] - np.sin(4 * x[:, 0])) ** 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Kumo-Small")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--kind", choices=["ei", "pi", "ucb"], default="ei")
    args = parser.parse_args()

    model = tk.AutoModel.from_name(
        args.model, task="regression", device=args.device, num_estimators=2, random_state=42
    )
    if not model.supports_distribution:
        parser.error("Choose a regressor with predictive distributions")
    pool = np.random.default_rng(42).uniform(size=(256, 2))
    observed, candidates = pool[:16], pool[16:]
    losses = evaluate(observed)
    print(f"Initial best loss {losses.min():.6f}")
    for step in range(5):
        model.fit(observed, losses)
        prediction = model.predict_distribution(candidates)
        scores = tk.acquisition_scores(prediction, kind=args.kind, best_f=losses.min(), maximize=False)
        index = scores.argmax()
        chosen = candidates[[index]]
        observed = np.vstack([observed, chosen])
        losses = np.append(losses, evaluate(chosen))
        candidates = np.delete(candidates, index, axis=0)
        print(f"Round {step + 1}  loss {losses[-1]:.6f}  best {losses.min():.6f}")


if __name__ == "__main__":
    main()
