# Contributing to TabKit

You can help with code, documentation, experiments and reviews. For a first contribution, try a [Quickstart](docs/quickstart.md) example, clarify a step that tripped you up or reproduce a reported bug.

## Where to start

Search [issues](https://github.com/LAMDA-Tabular/TabKit/issues) and [pull requests](https://github.com/LAMDA-Tabular/TabKit/pulls) for related work. If someone is already working on the change, share a reproduction or review their patch.

- **Open an issue** to report a bug, request a feature or discuss a design. We recommend discussing new models, benchmarks, data priors, training strategies and major architecture changes before starting substantial work.
- **Open a [pull request](#pull-requests) directly** for a documentation fix, a bug fix with a regression test, a performance improvement with before-and-after measurements or any completed implementation. This includes new models and benchmarks. No prior issue is required.
- **Open a draft PR** if you have working code and want feedback while you finish tests, training or evaluation.

| Issue template | What to include |
|---|---|
| [Original model](https://github.com/LAMDA-Tabular/TabKit/issues/new?template=original-model.yml) | Explain the architecture, training data or prior, budget and validation plan. You can propose an idea before training the first checkpoint. |
| [Model integration](https://github.com/LAMDA-Tabular/TabKit/issues/new?template=model-adaptation.yml) | Check the [catalog](docs/models.md). Describe the architecture, target tasks and implementation plan. Link the paper, upstream code, weights and reference results where available. |
| [Benchmark integration](https://github.com/LAMDA-Tabular/TabKit/issues/new?template=benchmark-integration.yml) | Describe the suite, data access, split protocol and scoring. See [Add a benchmark](#add-a-benchmark). |
| [Bug report or proposal](https://github.com/LAMDA-Tabular/TabKit/issues/new?template=project-proposal.yml) | Include a minimal reproduction and environment for a bug, or a use case and verification plan for a feature. |

External contributors should [fork TabKit](https://github.com/LAMDA-Tabular/TabKit/fork), clone the fork and create a branch from `main`. Make one focused change, run the relevant checks below and open a PR from your branch to `LAMDA-Tabular/TabKit:main`.

## Local checks

[Create an environment](docs/installation.md#create-an-environment) with Python 3.12+ and run from the repository root. The package lives in [src/tabkit](src/tabkit/).

```bash
python -m pip install -e '.[test]'
CUDA_VISIBLE_DEVICES="" python -m pytest -q -ra
```

Reinstall after moving the checkout or changing package metadata. CI runs the CPU suite against an installed package.

| Change | Checks and examples |
|---|---|
| Model or inference code | Use [fixtures](tests/conftest.py), [tiny models](tests/tiny_models.py) and [inference checks](src/tabkit/testing.py) for cache replay, batching and gradients. |
| Registration or plugins | See [registration tests](tests/test_registration.py). |
| Benchmark execution | Install the [TabArena dependencies](benchmarks/tabarena/README.md#run-a-benchmark) and run `python -m pytest -q -m tabarena_cpu -ra`. These CPU checks use local data and small weights. |

## Documentation

Edit the Markdown in [docs](docs/README.md), [examples](examples/README.md) or [benchmarks](benchmarks/README.md). To add a guide, register its title, route and search description in [the sidebar](website/.vitepress/pages.mts). Keep relative links valid on GitHub. The site resolves them to published guides or repository files.

Keep notebooks in `examples/notebooks/` and link them from the [tutorial index](examples/README.md#tutorials). Register each notebook with `tutorial(...)` in the sidebar. The site builds HTML pages and [Markdown copies](https://lamda-tabular.github.io/TabKit/llms.txt) from saved cells and outputs without running the notebooks. Save a clean run before submitting changes.

The documentation build embeds the five-minute notebook in the [interactive demo](website/TabKit_in_5_minutes.html). If you change the experiment, refresh the demo's saved predictions as well.

Use Node.js 24 and npm from the repository root. The documentation build is independent of the Python environment.

```bash
npm --prefix website ci
npm --prefix website run dev
```

Run `npm --prefix website run build` to check links and generate `site/`. To preview the result, run `npm --prefix website run preview` and open the printed URL under `/TabKit/`.

The [Documentation workflow](.github/workflows/docs.yml) builds documentation changes on pull requests and deploys them from `main`. For the initial deployment, set **Settings → Pages → Source** to **GitHub Actions**. You can also run the workflow manually on `main`.

## Pull requests

- Fill in the [PR template](.github/PULL_REQUEST_TEMPLATE.md). Explain the change, link any related issue and give reviewers a command they can run. For a bug fix, include a regression test that fails on `main` and passes with the fix.
- Report tests and any skips. For performance changes, compare quality and timing before and after on the same workload, hardware and precision. Match warmup and timing boundaries.
- Write documentation and comments in English. Update relevant examples. For an extension, add a runnable guide with inputs, outputs and limitations to the [extension index](docs/extensions/README.md).
- Keep private data, weight files, credentials, fitted snapshots and local paths out of Git. Review logs before sharing.
- Check CI and respond to review comments. To help review another PR, try its reproduction steps and share specific findings, including any unexpected output.

### Maintainer workflow

Keep `main` ready for release. Maintainers use short-lived branches based on the latest `main` and open PRs for their own changes too. Use a descriptive branch name such as `feat/mixture-prior` or `fix/cache-replay`.

Review the latest diff, resolve feedback and wait for [CPU tests](.github/workflows/tests.yml) and any applicable [TabArena](.github/workflows/tabarena.yml) and [documentation](.github/workflows/docs.yml) checks to pass. Maintainers may then merge their own PRs. Use **Squash and merge** by default and delete the project branch after merging. Periodically [publish a release](#publish-a-release) from a tested commit on `main`.

Maintainers may push a tiny, self-contained correction directly to `main` after checking it locally. Examples include fixing a typo, repairing a documentation link or updating a badge. Use a PR for changes to behavior, public APIs, dependencies, benchmark results, CI or publishing, even if the diff is a single line.

## Licensing and attribution

Original contributions to TabKit use the [Apache License 2.0](LICENSE). When adapting external code, identify the upstream source and revision, retain its copyright and license notices, and describe the changes in the modified files. Keep license texts and notices alongside the relevant model or shared component. Update the [third-party index](THIRD_PARTY_LICENSES.md) and check that the `license-files` patterns in [pyproject.toml](pyproject.toml) include them in both the source distribution and the wheel. Document separate checkpoint terms on their own.

## Add a model

You can propose an idea before training or submit a completed model directly as a PR. For every new architecture, adaptation or variant, reviewers must be able to load the released weights and reproduce the **TabArena-Lite results**. BeyondArena Lite results are optional.

1. **Implement and test.** For an [original architecture](docs/develop-a-model.md), include a reproducible training recipe and [check training and reload](docs/develop-a-model.md#check-an-original-model). For an [adaptation](docs/native-model-adaptation.md), identify the upstream revision, reuse shared components and compare predictions with the original implementation where available.
2. **Link the weights.** For each supported task and size, give the checkpoint URL or Hub ID, exact revision and filename, license and access steps. Link to the publisher's release for an adaptation. For gated weights, explain how reviewers can obtain access. Keep the files outside the repository.
3. **Verify the release.** Run the [model checks](docs/native-model-adaptation.md#verify-a-model) with those weights. Include a runnable loading and prediction example with expected output. Tiny random checkpoints are useful for unit tests only.
4. **Report measured results.** Run TabKit with the released checkpoint on every applicable TabArena-Lite split. Link the completed results table, commands and split-level results in the PR. For fit and inference separately, report median seconds per 1,000 rows and cumulative seconds across completed splits.
5. **Update the catalog.** Copy the [model card template](docs/model-cards/TEMPLATE.md) to `docs/model-cards/<family>.md` or extend the family card. Match each variant to its weights and results. Link the card from the [catalog](docs/models.md) and update the [README model list](README.md#supported-models).

| Suite | Protocol and coverage | PR results |
|---|---|---|
| [TabArena-Lite](benchmarks/tabarena/README.md#run-a-benchmark) | 51 `r0f0` splits, eight validation folds and full refit. Report Elo only for 51/51. | **Required** · [Results table](.github/PULL_REQUEST_TEMPLATE/tabarena-lite.md) |
| [BeyondArena Lite](benchmarks/tabarena/README.md#beyondarena-lite) | 142 `r0f0` splits with task-specific validation and refit. Report Improvability (%), Elo and the baseline pool. | Optional · [Results table](.github/PULL_REQUEST_TEMPLATE/beyondarena-lite.md) |

For each suite you report, [pair TabKit (`native`) with the upstream adapter (`official`)](docs/native-model-adaptation.md#evaluate-a-model) on matching hardware, checkpoints and splits when available. If the adapter is unavailable, mark only the upstream row N/A. Label partial runs, list failed or excluded splits and share split errors and timings. Keep each suite's scores separate.

## Add a benchmark

<!-- #region add-a-benchmark -->
Use [TALENT](benchmarks/talent/README.md) as an example for fixed splits or [TabArena and BeyondArena](benchmarks/tabarena/README.md) for protocols with validation and refitting.

1. **Describe the protocol.** In a [benchmark proposal](https://github.com/LAMDA-Tabular/TabKit/issues/new?template=benchmark-integration.yml) or directly in your PR, link the upstream release and describe the datasets, access terms, tasks, splits, metrics and aggregation rules.
2. **Connect the estimator.** If the suite needs an adapter, wrap TabKit's [public estimator](docs/inference.md) in `src/tabkit/integrations/`, as in the [TALENT adapter](src/tabkit/integrations/talent.py). Put suite dependencies under `[dependency-groups]` in [pyproject.toml](pyproject.toml).
3. **Implement the runner.** Keep dataset selection, validation, refitting and scoring under `benchmarks/<suite>/`. Follow the [TALENT runner](benchmarks/talent/main.py) to reuse [shared inference options](benchmarks/_inference.py) and support a small run with `--datasets`. Keep test labels out of fitting and model selection.
4. **Record results.** Use the [shared helpers](benchmarks/_common.py) to write the protocol, environment and model settings to `run.json` and one row per split to `scores.csv`. Include the task metric and [timing fields](benchmarks/README.md#read-the-results) `fit_s_1k` and `infer_s_1k`. Document what each timer includes and which row counts you use.
5. **Verify the protocol.** Check split IDs against the upstream suite and score the same predictions with both evaluators. Add [CPU tests](tests/test_talent.py) with local data for split selection, metric direction and timing.
6. **Document and submit.** Add setup instructions and a runnable example to `benchmarks/<suite>/README.md`. Link it from the [benchmark index](benchmarks/README.md) and [documentation sidebar](website/.vitepress/pages.mts). In the PR, include the command, checkpoint, results, completed and expected split counts, and any failures or exclusions.
<!-- #endregion add-a-benchmark -->

## Publish a release

TabKit ships on PyPI as `tfmkit` and imports as `tabkit`. The `tabkit-tfm` metapackage depends on the matching `tfmkit` release. Its [builder](scripts/build_alias.py) reads the version, Python requirement and extras from the tested wheel. Only `tfmkit` provides Python code.

1. Before each project's first release, [add a pending publisher on PyPI](https://pypi.org/manage/account/publishing/) for that name. Both projects use owner `LAMDA-Tabular`, repository `TabKit`, workflow `publish.yml` and GitHub environment `pypi`.
2. Run [Publish to PyPI](.github/workflows/publish.yml) with `publish_tag` empty to build and test without uploading. Keep Git dependencies in `[dependency-groups]` so Python package indexes can accept the release metadata.
3. Publish a stable GitHub Release at the tested commit. `setuptools-scm` derives the version from the tag. The workflow tests the installed wheel, then publishes `tfmkit` followed by `tabkit-tfm` through PyPI Trusted Publishing. Drafts, pre-releases and tag pushes alone do not publish packages.

To check both packages locally, run these commands in a clean checkout.

```bash
python -m pip install build tomli-w twine
python -m build
python scripts/build_alias.py dist/*.whl build/alias
python -m twine check --strict dist/* build/alias/*
```

To publish an existing stable GitHub Release, run **Publish to PyPI** from `main` with `publish_tag` set to the exact tag, such as `v0.1.0`. This uploads to PyPI.

- If both packages are missing, leave `alias_only` unchecked. The workflow verifies the SHA-256 digests of the attached wheel and source distribution or builds both from the tag if neither is attached.
- If only `tabkit-tfm` is missing, check `alias_only`. The workflow downloads the published `tfmkit` wheel from PyPI, tests it against the tag and uploads only the metapackage.
