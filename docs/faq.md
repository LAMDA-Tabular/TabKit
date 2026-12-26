# Frequently asked questions about TabKit

## How do I install TabKit for tabular foundation models?

Install [`tfmkit`](https://pypi.org/project/tfmkit/) with Python 3.12+ and PyTorch 2.9+. The Python module is `tabkit`. The alternative package [`tabkit-tfm`](https://pypi.org/project/tabkit-tfm/) installs the matching `tfmkit` release with the same extras. Choose either installation name. The PyPI project named `tabkit` is unrelated.

```bash
python -m pip install 'tfmkit[kumo,lattice]'
python -m tabkit list-models
```

The [installation guide](installation.md) covers CPU and CUDA builds. The website follows the main branch. Check your release with `python -m pip show tfmkit` and [install from source](installation.md#install-from-source) for unreleased features.

## Which model should I try first?

Start with [Kumo-Small](models/kumo.md) or [Lattice-tiny](models/lattice.md) for a small classification or regression task. The [five-minute tutorial](../examples/notebooks/TabKit_in_5_minutes.ipynb) runs both on CPU. For a larger comparison, choose a metric, select the best model on a validation set and reserve a separate [test set](../examples/notebooks/compare_models.ipynb).

## How do I switch from one model to another?

Install the extras for both models, then change the name passed to `tk.AutoModel.from_name`. For example, `tk.AutoModel.from_name("TabICLv2", task="regression")` uses the same `fit` and `predict` methods as Kumo-Small. Check the [catalog](models.md#find-a-model) for capabilities such as regression distributions or input gradients.

## Does fit train the model?

For pretrained estimators, `fit(X, y)` prepares the labeled examples and keeps the weights fixed. New queries attend to these examples during in-context learning. To update the weights on your table, use [fine-tuning](finetuning.md). To train a new network, start with [DeepNW](../examples/notebooks/pretrain_deepnw.ipynb).

## Can I use a DataFrame with categorical features?

Yes. Pass `X` and `y` separately. For integer-coded categories, use `model.fit(X, y, categorical_columns=["city"])`. TabKit aligns DataFrame columns by name. Keep array columns in the same order as at fit time. See [table inference](inference.md).

## Can I run offline?

The model catalog works without weights. For prediction, download the [checkpoint](models.md#checkpoint-notes) and install its dependencies before going offline. Supply `weights=` with the file or directory the family expects. Some publishers require access approval. The [TabPFN guide](models/tabpfn.md) shows how to load a local checkpoint.

## How can I reduce memory use without changing the ensemble?

Try `member_batch_size=1` to process one member at a time, then lower `query_batch_size` for independent queries. Setting `num_estimators=1` changes the prediction by using only one member. See [batching and caching](runtime.md#batching) and the [timing tutorial](../examples/notebooks/benchmark_tfms.ipynb).

## Where can coding agents read the docs?

The [Markdown index](https://lamda-tabular.github.io/TabKit/llms.txt) links to the [quickstart](https://lamda-tabular.github.io/TabKit/markdown/quickstart.md), model guides, tutorials and API examples as plain Markdown. Use **View as Markdown** at the end of a guide to open its plain-text version.
