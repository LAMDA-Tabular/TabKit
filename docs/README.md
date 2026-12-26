# TabKit documentation

[Install TabKit](installation.md), then follow the [quickstart](quickstart.md) to compare Kumo-Small and Lattice-tiny on Iris, run regression or train a small classifier on CPU.

[Model catalog](models.md) · [Runnable examples](../examples/README.md) · [Architecture](architecture.md) · [Benchmarks](../benchmarks/README.md) · [FAQ](faq.md) · [Markdown for coding agents](https://lamda-tabular.github.io/TabKit/llms.txt)

## Predict on a table

With a [scikit-learn-style estimator](inference.md), `fit(X, y)` prepares the labeled rows (the **support set**) and keeps the pretrained weights fixed. Call `predict(X_query)` on each new batch of rows to reuse that context.

| Goal | Guide |
|---|---|
| Find a model for your task before downloading weights | [Filter by capability](models.md#find-a-model) · [Checkpoint requirements](models.md#checkpoint-notes) |
| Load a model and predict labels, probabilities or values | [Table inference](inference.md) |
| Control which examples the model sees | [Select support rows](inference.md#choose-the-context) · [Retrieve neighbors per query](inference.md#choose-support-per-query) |
| Change preprocessing, ensembling or output aggregation | [Processing recipes](processing.md) |
| Reuse settings, weights or a fitted table | [Saving and loading](checkpoints.md) |

## Train a model

Use the [PyTorch interface](pytorch.md) to work directly with a network. [`Trainer`](trainer.md) accepts your own tables or a stream of synthetic tasks.

| Goal | Guide |
|---|---|
| Adapt pretrained weights to one table | [Fine-tuning](finetuning.md) |
| Pretrain a new architecture | [Define a network](develop-a-model.md#design-a-network) · [Train an original model](develop-a-model.md#train-an-original-architecture) |
| Customize synthetic training tables | [Online priors](priors.md) · [Mix generators](priors.md#mix-generators) · [Register a step](priors.md#register-a-step) |
| Compare architectures on the same training tasks | [Choose a data source](trainer.md#choose-a-data-source) · [Share a pretraining recipe](develop-a-model.md#compare-architectures-with-one-recipe) |
| Monitor validation metrics and resume training | [Callbacks and early stopping](trainer.md#callbacks-and-early-stopping) · [Checkpoints](trainer.md#save-and-restore-optimization-state) · [Trackio](trainer.md#log-training-with-trackio) |
| Scale up a training run | [Multi-stage training](trainer.md#train-in-stages) · [Mixed precision and distributed training](trainer.md#mixed-precision-and-distributed-training) |
| Reuse a trained model for prediction | [Save the processor and decoder](trainer.md#save-and-reuse-the-processor) · [Export to the Hub](trainer.md#export-and-publish-a-trained-head) |

## Research and applications

| Goal | Guide |
|---|---|
| Inspect row embeddings, member scores or predictive distributions | [Analyze predictions](predictions.md) |
| Run a forward pass or compute input gradients | [PyTorch](pytorch.md) · [Input gradients](pytorch.md#input-gradients) |
| Study distribution shift, semi-supervised learning or streaming data | [Research examples](../examples/README.md#research-examples) |
| Impute values, quantify uncertainty or explain predictions | [Extensions](extensions/README.md) |

## Evaluate and extend models

- [Inspect inference](runtime.md) to see which batches, caches and kernels a request used.
- [Run benchmarks](../benchmarks/README.md) on TabArena, BeyondArena or TALENT.
- [Add a model](native-model-adaptation.md) using the [architecture guide](architecture.md) and [offline example](../examples/templates/add_model.py).
- Follow the [model contribution checklist](../CONTRIBUTING.md#add-a-model) to link released weights, a [model card](model-cards/TEMPLATE.md) and TabArena-Lite results. BeyondArena Lite results are optional.
- [Add a benchmark](../CONTRIBUTING.md#add-a-benchmark) with a reproducible example and checks against its upstream evaluator.
