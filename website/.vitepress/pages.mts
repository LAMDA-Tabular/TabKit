import { copyFileSync, cpSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { dirname, join, posix, relative } from 'node:path'
import { fileURLToPath } from 'node:url'
import { renderNotebook } from './notebooks.mts'

export const repository = 'https://github.com/LAMDA-Tabular/TabKit'
export const site = 'https://lamda-tabular.github.io/TabKit/'
export const demo = 'TabKit_in_5_minutes'
const root = fileURLToPath(new URL('../../', import.meta.url))
const pages = join(root, 'website/.pages')
const assets = join(pages, 'public')
const illustrations = ['tabkit-icon.svg', 'tabkit-icon.png', 'tabkit-architecture.svg']
const routes = new Map<string, string>()
type Page = { text: string; source: string; description: string; title?: string }
export const sources = new Map<string, Page>()

function page(text: string, route: string, description: string, options: Partial<Pick<Page, 'source' | 'title'>> = {}) {
  const source = options.source ?? `docs/${route}.md`
  sources.set(`${route}.md`, { text, source, description, title: options.title })
  routes.set(source, `/${route}.html`)
  return { text, link: `/${route}.html` }
}

function tutorial(label: string, notebook: string, slug: string, description: string, title?: string) {
  return page(label, `tutorials/${slug}`, description, { source: `examples/notebooks/${notebook}.ipynb`, title })
}

export const sidebar = [
  {
    text: 'Get started',
    collapsed: false,
    items: [
      page('Overview', 'guides', 'Find the right guide for table inference, research, model development, training or benchmarking.', { source: 'docs/README.md', title: 'Guides for users and model developers' }),
      page('Installation', 'installation', 'Install tfmkit with pip, uv or Conda, choose a CPU or CUDA build of PyTorch and verify that import tabkit works.', { title: 'Install TabKit with pip, uv or Conda' }),
      page('Quickstart', 'quickstart', 'Use Kumo-Small and Lattice-tiny on Iris, predict continuous values and train a small classifier on CPU.', { title: 'Get started with tabular foundation models in Python' }),
      page('FAQ', 'faq', 'Learn which package to install, when fit changes weights, how to run offline and how to select a model for your table.'),
    ],
  },
  {
    text: 'Tutorials',
    collapsed: true,
    items: [
      page('Runnable examples', 'examples', 'Run Python examples for prediction, processing, training and research, or explore interactive notebooks in Colab.', { source: 'examples/README.md' }),
      tutorial('TabKit in 5 minutes', demo, 'five-minutes', 'Compare Kumo-Small and Lattice-tiny on handwritten digits. See which mistakes disappear when you double the labeled context.', 'TabKit in 5 minutes with Kumo-Small and Lattice-tiny'),
      tutorial('Classification', 'classification', 'classification', 'Predict Iris species, inspect class probabilities and a confusion matrix, then select the positive class for binary ROC AUC.'),
      tutorial('Regression', 'regression', 'regression', 'Predict a continuous score on Diabetes, compare mean absolute error with a median baseline and check prediction interval coverage.'),
      tutorial('Time series forecasting', 'forecasting', 'forecasting', 'Turn AirPassengers into a regression table, forecast twelve months at a time and backtest against a seasonal baseline.'),
      tutorial('Compare three classifiers', 'compare_models', 'compare-models', 'Choose between Lattice, Kumo-Small and TabICLv2 on Wine with validation log loss, paired resampling and a final held-out test.'),
      tutorial('Explain a prediction', 'interpretability', 'interpretability', 'Explain an Iris misclassification with permutation importance, a SHAP waterfall, PDP and ICE curves. Compare attention with the effect of removing training rows.'),
      tutorial('Embeddings and imputation', 'explore_embeddings_and_imputation', 'embeddings-and-imputation', 'Recover missing wine measurements with Lattice-tiny and compare nearest neighbors from Kumo-Small embeddings with raw pixels.'),
      tutorial('Distribution shift', 'research_with_tfms', 'distribution-shift', 'Simulate a sensor reversal and test how context selection, numerical transforms and pooling affect predictions under concept drift.'),
      tutorial('Pretrain DeepNW', 'pretrain_deepnw', 'pretrain-deepnw', 'Learn a kernel on synthetic tables, export the trained DeepNW network and transfer it to a different number of features on Iris.', 'Build and pretrain a tabular foundation model with PyTorch'),
      tutorial('Distill a model', 'distill_a_tfm', 'distillation', 'Use out-of-fold probabilities from Kumo-Small to train a logistic regression student and compare it with a hard-label baseline.'),
      tutorial('Time fit and prediction', 'benchmark_tfms', 'benchmark', 'Measure how request size affects CPU latency, normalize times per 1,000 rows and move from a local experiment to TabArena-Lite.', 'Benchmark fit and inference time for tabular foundation models'),
    ],
  },
  {
    text: 'Models',
    collapsed: true,
    items: [
      page('Model catalog', 'models', 'Find model names, supported tasks, installation extras, checkpoints and PyTorch source for each tabular foundation model.', { title: 'Supported models including TabPFN, TabICL, Kumo and Lattice' }),
      page('Causilo', 'models/causilo', 'Fit Causilo-1.5 with a bounded support set and inspect which labeled rows enter the context.'),
      page('EXAONE-Tabular 1.5', 'model-cards/exaone-tabular-1.5', 'Check EXAONE-Tabular-1.5 weight access, architecture, configuration, prediction examples and benchmark results.'),
      page('FirePFN', 'model-cards/firepfn', 'Encode labeled rows with bidirectional state space layers and query the fitted context for class probabilities or quantiles.'),
      page('Inpriora', 'models/inpriora', 'Run Inpriora on a mixed table, reuse a fitted context, and inspect feature widths and sampling limits.'),
      page('Kumo', 'models/kumo', 'Compare Kumo-Small, Medium and Large, extract embeddings and inspect how attention heads affect cache storage.'),
      page('Lattice', 'models/lattice', 'Compare Lattice and Lattice-tiny class probabilities with identical support rows and learn how feature views and pooling work.'),
      page('LightPFN', 'models/lightpfn', 'Choose a LightPFN generation, predict in batches and check when the model can reuse a support cache.'),
      page('RefineICL-2', 'model-cards/refineicl-2', 'Run the native eight-member classifier or regressor, inspect task registers and find both public checkpoints.'),
      page('Seldon', 'models/seldon', 'Run Seldon-Mini and Seldon with categorical columns, inspect class order and choose an ensemble and cache strategy.'),
      page('TabICL', 'models/tabicl', 'Choose between TabICL and TabICLv2, estimate regression quantiles and understand column encoding and row attention.'),
      page('TabPFN', 'models/tabpfn', 'Load a local TabPFN-3.5 or Fast checkpoint, switch tasks and inspect ensemble members, weights and cache settings.'),
    ],
  },
  {
    text: 'Inference',
    collapsed: true,
    items: [
      page('Predict on a table', 'inference', 'Fit a frozen model to labeled rows, predict with a scikit-learn-style API and select context for streams or individual queries.'),
      page('Processing recipes', 'processing', 'Control feature transforms, target scaling and ensemble pooling while holding the model and data fixed.'),
      page('Analyze predictions', 'predictions', 'Inspect class probabilities, predictive distributions, embeddings and individual ensemble members.'),
      page('Saving and loading', 'checkpoints', 'Save a prediction recipe, reload a fitted estimator or share a model bundle through the Hugging Face Hub.'),
      page('Performance', 'runtime', 'Choose attention precision, KV cache placement, query batch sizes and fused operators, then check actual runtime behavior.', { title: 'Efficient TFM inference with attention, KV caching and quantization' }),
    ],
  },
  {
    text: 'Training',
    collapsed: true,
    items: [
      page('PyTorch interface', 'pytorch', 'Run a PyTorch forward pass on encoded tables, access hidden states and differentiate model outputs with respect to inputs.'),
      page('Trainer', 'trainer', 'Configure training episodes, losses, optimizers, validation, callbacks and checkpoints with the TabKit Trainer.', { title: 'Train a tabular foundation model with Trainer' }),
      page('Fine-tuning', 'finetuning', 'Fine-tune a pretrained classifier or regressor on your own table and select a checkpoint with validation data.', { title: 'Fine-tune a tabular foundation model on your own data' }),
      page('Online priors', 'priors', 'Generate synthetic training tables, mix Kumo and TabICLv2 priors or register a custom generator.'),
      page('Pretraining from scratch', 'develop-a-model', 'Design a PyTorch architecture, pretrain on synthetic tables and compare checkpoints with a random forest.', { title: 'How to pretrain a tabular foundation model from scratch' }),
    ],
  },
  {
    text: 'Benchmarks',
    collapsed: true,
    items: [
      page('Protocols', 'benchmarks', 'Select TabArena, BeyondArena or TALENT, run a checkpoint through the benchmark CLI and interpret timing fields.', { source: 'benchmarks/README.md' }),
      page('TabArena & BeyondArena', 'tabarena', 'Compare accuracy, Elo, fit time and inference speed across tabular foundation models on TabArena-Lite and BeyondArena.', { source: 'benchmarks/tabarena/README.md', title: 'TabArena and BeyondArena results for tabular foundation models' }),
      page('TALENT', 'talent', 'Evaluate classification and regression models on fixed TALENT splits and compare scores, ranks and timing.', { source: 'benchmarks/talent/README.md' }),
    ],
  },
  {
    text: 'Extensions',
    collapsed: true,
    items: [
      page('Overview', 'extensions/index', 'Explore reusable tools for inference, uncertainty, interpretation and ensembles across tabular models.', { source: 'docs/extensions/README.md' }),
      page('Out-of-fold learning', 'extensions/oof', 'Collect held-out probabilities for calibration, stacking and ensemble evaluation.'),
      page('Prediction tools', 'extensions/prediction-tools', 'Audit labels, report uncertainty or distill predictions into a smaller model with out-of-fold training data.'),
      page('Context tools', 'extensions/context-tools', 'Sample context, measure individual row influence and compare two models with paired resampling.'),
      page('Imbalanced classification', 'extensions/imbalanced-classification', 'Compare class balancing, prior correction and resampling for an imbalanced classification task.'),
      page('Monotone prediction', 'extensions/monotone', 'Apply and check monotonicity constraints on predicted scores and choose a reference distribution.'),
      page('Conformal prediction', 'extensions/conformal-prediction', 'Build calibrated prediction sets for classification and intervals for regression using a held-out calibration set.'),
      page('Binary decisions', 'extensions/binary-decision-threshold', 'Choose a probability threshold on validation rows and apply it to new examples without refitting the classifier.'),
      page('Multiclass decisions', 'extensions/multiclass-decision-threshold', 'Tune per-class decision thresholds from validation or out-of-fold probabilities for a multiclass classifier.'),
      page('Many-class classification', 'extensions/many-class', 'Classify more labels than a single prediction head can represent and combine the resulting probabilities.'),
      page('Multi-output classification and regression', 'extensions/multioutput', 'Predict several targets while keeping each target separate from its input features and evaluation labels.'),
      page('Conditional prediction', 'extensions/conditional-prediction', 'Estimate missing columns from observed features and run a conditional randomization test.'),
      page('Interpretability', 'extensions/interpretability', 'Inspect how individual features and feature interactions contribute to tabular predictions.'),
      page('Permutation importance', 'extensions/grouped-permutation-importance', 'Permute related columns together and measure the change in prediction quality on held-out rows.'),
      page('Unsupervised learning', 'extensions/unsupervised', 'Fit column predictors for imputation, outlier scoring and synthetic table generation.'),
      page('TabEBM', 'extensions/tabebm', 'Generate class-conditional examples with an energy-based model derived from a tabular classifier.'),
      page('Fitted ensembles', 'extensions/fitted-ensemble', 'Combine already fitted estimators and align their classes before averaging predictions.'),
      page('Ensemble weights', 'extensions/ensemble-weights', 'Learn how much weight to assign each model from its predictions on held-out examples.'),
      page('Ensemble disagreement', 'extensions/ensemble-disagreement', 'Find rows where fitted classifiers or regressors disagree and inspect their individual predictions.'),
      page('Adaptive ensembles', 'extensions/adaptive-ensemble', 'Choose which rows receive extra model evaluations under a budget or confidence threshold.'),
    ],
  },
  {
    text: 'Contributing',
    collapsed: true,
    items: [
      page('Contribution guide', 'contributing', 'Learn how to test a change, submit a pull request and report reproducible model and benchmark results.', { source: 'CONTRIBUTING.md', title: 'Contribution guide' }),
      page('Architecture', 'architecture', 'Trace a prediction through model registration, processing, the PyTorch network and cache management.'),
      page('Add a model', 'native-model-adaptation', 'Create a standalone plugin, replace a network component or integrate a new model into the TabKit catalog.'),
      { text: 'Model card template', link: `${repository}/blob/main/docs/model-cards/TEMPLATE.md` },
      page('Add a benchmark', 'add-a-benchmark', 'Add a benchmark adapter and verify dataset splits, scoring and timing against its reference implementation.', { source: 'CONTRIBUTING.md#add-a-benchmark' }),
    ],
  },
]

// Render repository links as site routes when a guide exists, otherwise link to GitHub.
export function resolveLink(file: string, href: string, markdown = false) {
  const source = sources.get(file)?.source
  if (!source || href.startsWith('#')) return href
  const onGitHub = href.startsWith(repository + '/blob/main/')
  if (!onGitHub && /^[a-z]+:/i.test(href)) return href
  const [path, fragment] = href.split('#')
  const hash = fragment ? `#${fragment}` : ''
  const target = onGitHub ? path.slice(repository.length + '/blob/main/'.length)
    : path.startsWith('/') ? path.slice(1) : posix.join(posix.dirname(source), path)
  const section = fragment && routes.get(target + hash)
  const route = section || routes.get(target)
  if (route) {
    const link = markdown ? site + 'markdown/' + route.slice(1).replace(/\.html$/, '.md') : route
    return link + (section ? '' : hash)
  }
  if (path.startsWith('/')) return markdown ? site + href.slice(1) : href
  if (target === 'README.md') {
    const quickstart = markdown ? site + 'markdown/quickstart.md' : '/quickstart.html'
    if (fragment === 'quickstart') return quickstart
    if (fragment === 'pretrain-and-fine-tune-models') return quickstart + '#train-from-scratch'
  }
  if (onGitHub) return href
  if (posix.dirname(target) === 'docs/assets' && illustrations.includes(posix.basename(target))) {
    return (markdown ? site : '/') + posix.basename(target) + hash
  }
  if (target.startsWith('benchmarks/tabarena/results/') && target.endsWith('.svg')) {
    return target.replace('benchmarks/tabarena/results/', (markdown ? site : '/') + 'plots/') + hash
  }
  const directory = statSync(join(root, target)).isDirectory()
  return `${repository}/${directory ? 'tree' : 'blob'}/main/${target}${hash}`
}

function publishMarkdown(file: string, contents: string) {
  const dest = join(assets, 'markdown', file)
  mkdirSync(dirname(dest), { recursive: true })
  // Keep links usable in a standalone download. Leave example code untouched.
  const plain = contents.split(/^```/m).map((part, i) => i % 2 ? part : part
    .replace(/<!-- #(?:end)?region .*?-->\n?/g, '')
    .replace(/<div v-pre>(.*?)<\/div>/gs, '$1')
    .replace(/\]\(([^)\s]+)\)/g, (_, href) => `](${resolveLink(file, href, true)})`)
  ).join('```')
  writeFileSync(dest, plain)
}

function publishIndex() {
  const lines = [
    '# TabKit', '',
    '> A unified PyTorch framework for training, running and benchmarking tabular foundation models.', '',
    'Install `tfmkit` and use `import tabkit as tk`. The PyPI project named `tabkit` is unrelated.',
    'These guides follow the main branch. Check the installed version before using development features.', '',
    `- [Repository](${repository})`,
    '- [PyPI](https://pypi.org/project/tfmkit/)',
  ]
  for (const group of sidebar) {
    lines.push('', `## ${group.text}`, '')
    for (const { text, link } of group.items) {
      const file = link.slice(1).replace(/\.html$/, '.md')
      const page = sources.get(file)
      if (page) lines.push(`- [${text}](${site}markdown/${file}) — ${page.description}`)
    }
  }
  writeFileSync(join(assets, 'llms.txt'), lines.join('\n') + '\n')
}

function prepareTutorial(file: string, source: string, bytes: Buffer) {
  const slug = posix.basename(file, '.md')
  const name = posix.basename(source)
  mkdirSync(join(assets, 'notebooks'), { recursive: true })
  writeFileSync(join(assets, 'notebooks', name), bytes)
  const notebook = `notebooks/${name}`
  const colab = `[Open in Colab](https://colab.research.google.com/github/LAMDA-Tabular/TabKit/blob/main/${source})`
  const extra: string[] = []
  if (name === demo + '.ipynb') {
    extra.push(`[Try the interactive demo](${site}${demo}.html)`)
    const html = readFileSync(join(root, 'website', `${demo}.html`), 'utf8')
    writeFileSync(join(assets, `${demo}.html`), html.replaceAll(`../${source}`, `data:application/octet-stream;base64,${bytes.toString('base64')}`))
  }
  const content = renderNotebook(bytes, slug, assets)
  const withLinks = (download: string) => content.replace(/^# .+/, heading =>
    heading + '\n\n' + [colab, download, ...extra].join(' · '))
  writeFileSync(join(pages, file), withLinks(`<a href="${new URL(site).pathname}${notebook}" download>Download notebook</a>`))
  publishMarkdown(file, withLinks(`[Download notebook](${site}${notebook})`))
}

export function modelCoverage() {
  const catalog = readFileSync(join(root, 'docs/models.md'), 'utf8')
  const counts = catalog.match(/\d+ variants across \d+ model families/)
  if (!counts) throw new Error('Missing coverage summary in docs/models.md')
  return counts[0]
}

export function preparePages() {
  rmSync(pages, { recursive: true, force: true })
  mkdirSync(assets, { recursive: true })
  copyFileSync(join(root, 'website/.vitepress/index.md'), join(pages, 'index.md'))
  for (const name of illustrations) copyFileSync(join(root, 'docs/assets', name), join(assets, name))
  cpSync(join(root, 'benchmarks/tabarena/results'), join(assets, 'plots'), {
    recursive: true,
    filter: path => statSync(path).isDirectory() || path.endsWith('.svg'),
  })
  for (const [file, { text, source }] of sources) {
    const dest = join(pages, file)
    const [path, region] = source.split('#')
    const original = join(root, path)
    const bytes = readFileSync(original)
    mkdirSync(dirname(dest), { recursive: true })
    if (path.endsWith('.ipynb')) {
      prepareTutorial(file, source, bytes)
      continue
    }

    // Keep VitePress watching the original Markdown during development.
    const include = relative(dirname(dest), original).replaceAll('\\', '/')
    const heading = region ? `# ${text}\n\n` : ''
    writeFileSync(dest, `${heading}<!--@include: ${include}${region ? '#' + region : ''}-->\n`)
    const contents = bytes.toString('utf8')
    const body = region ? contents.split(`<!-- #region ${region} -->`)[1]?.split('<!-- #endregion')[0] : contents
    if (!body) throw new Error(`No content for ${source}`)
    publishMarkdown(file, heading + body.trimStart())
  }
  publishIndex()
}
