"""Fit one table, serve several batches, and restore the fitted context locally."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

import tabkit as tk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Kumo-Small")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cache-content", choices=("auto", "kv", "repr"))
    args = parser.parse_args()

    x, y = load_wine(return_X_y=True, as_frame=True)
    x_train, x_test, y_train, _ = train_test_split(x, y, stratify=y, random_state=42)
    context = tk.TabTensor.from_pandas(x_train)
    queries = tk.TabTensor.from_pandas(x_test)

    options = {"cache_content": args.cache_content} if args.cache_content else {}
    model = tk.AutoModel.from_name(args.model, task="classification", device=args.device, **options)
    model.fit(context, y_train)
    cache = model.cache_info()
    if cache is not None:
        print(f"Context: {cache.rows} rows, {cache.kind}")
        for device, size in cache.bytes_by_device.items():
            print(f"  {device} {size / 2**20:.2f} MiB")
    for start in range(0, len(queries), 16):
        batch = queries[start : start + 16]
        print(f"Batch {start // 16 + 1}", model.predict(batch))

    # A fitted snapshot includes private table state. Only load files you trust.
    with TemporaryDirectory() as directory:
        path = Path(directory) / "wine.pt"
        before = model.predict_proba(queries[:3])
        model.save_fitted(path)
        model.clear()
        restored = tk.AutoModel.load_fitted(path, trusted=True)
        after = restored.predict_proba(queries[:3])
        print(f"Max probability change after reload: {np.max(np.abs(after - before)):.2g}")


if __name__ == "__main__":
    main()
