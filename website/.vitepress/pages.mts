import { copyFileSync, cpSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { dirname, join, posix, relative } from 'node:path'
import { fileURLToPath } from 'node:url'

export const repository = 'https://github.com/LAMDA-Tabular/TabKit'
const root = fileURLToPath(new URL('../../', import.meta.url))
const pages = join(root, 'website/.pages')
const sources = new Map<string, { text: string; source: string }>()
const routes = new Map<string, string>()
const illustrations = ['tabkit-icon.svg', 'tabkit-architecture.svg']

function page(text: string, route: string, source = `docs/${route}.md`) {
  sources.set(`${route}.md`, { text, source })
  routes.set(source, `/${route}.html`)
  return { text, link: `/${route}.html` }
}

export const sidebar = [
  {
    text: 'Get started',
    items: [
      page('Installation', 'installation'),
      page('Quickstart', 'quickstart'),
      page('Guide overview', 'guides', 'docs/README.md'),
      page('Model catalog', 'models'),
      page('Runnable examples', 'examples', 'examples/README.md'),
    ],
  },
  {
    text: 'Training',
    items: [
      page('PyTorch interface', 'pytorch'),
      page('Trainer', 'trainer'),
      page('Online priors', 'priors'),
      page('Pretraining from scratch', 'develop-a-model'),
      page('Fine-tuning', 'finetuning'),
    ],
  },
  {
    text: 'Inference',
    items: [
      page('Predict on a table', 'inference'),
      page('Processing recipes', 'processing'),
      page('Analyze predictions', 'predictions'),
      page('Saving and loading', 'checkpoints'),
      page('Performance', 'runtime'),
    ],
  },
  {
    text: 'Extensions',
    collapsed: true,
    items: [
      page('Overview', 'extensions/index', 'docs/extensions/README.md'),
      page('Conformal prediction', 'extensions/conformal-prediction'),
      page('Binary decisions', 'extensions/binary-decision-threshold'),
      page('Multiclass decisions', 'extensions/multiclass-decision-threshold'),
      page('Imbalanced classification', 'extensions/imbalanced-classification'),
      page('Monotone prediction', 'extensions/monotone'),
      page('Many-class classification', 'extensions/many-class'),
      page('Multi-output classification and regression', 'extensions/multioutput'),
      page('Conditional prediction', 'extensions/conditional-prediction'),
      page('Interpretability', 'extensions/interpretability'),
      page('Permutation importance', 'extensions/grouped-permutation-importance'),
      page('Unsupervised learning', 'extensions/unsupervised'),
      page('TabEBM', 'extensions/tabebm'),
      page('Fitted ensembles', 'extensions/fitted-ensemble'),
      page('Out-of-fold learning', 'extensions/oof'),
      page('Prediction tools', 'extensions/prediction-tools'),
      page('Context tools', 'extensions/context-tools'),
      page('Ensemble weights', 'extensions/ensemble-weights'),
      page('Ensemble disagreement', 'extensions/ensemble-disagreement'),
      page('Adaptive ensembles', 'extensions/adaptive-ensemble'),
    ],
  },
  {
    text: 'Benchmarks',
    items: [
      page('Protocols', 'benchmarks', 'benchmarks/README.md'),
      page('TabArena & BeyondArena', 'tabarena', 'benchmarks/tabarena/README.md'),
      page('TALENT', 'talent', 'benchmarks/talent/README.md'),
    ],
  },
  {
    text: 'Contributing',
    items: [
      page('Contribution guide', 'contributing', 'CONTRIBUTING.md'),
      page('Architecture', 'architecture'),
      page('Add a model', 'native-model-adaptation'),
      page('Add a benchmark', 'add-a-benchmark', 'CONTRIBUTING.md#add-a-benchmark'),
      { text: 'Model card template', link: `${repository}/blob/main/docs/model-cards/TEMPLATE.md` },
    ],
  },
]

// Include original Markdown so VitePress watches it during local development.
export function preparePages() {
  rmSync(pages, { recursive: true, force: true })
  mkdirSync(join(pages, 'public'), { recursive: true })
  copyFileSync(join(root, 'website/.vitepress/index.md'), join(pages, 'index.md'))
  // Embed the current notebook so the published demo also works offline.
  const demo = 'TabKit_in_5_minutes'
  const notebook = `examples/notebooks/${demo}.ipynb`
  const html = readFileSync(join(root, 'website', `${demo}.html`), 'utf8')
  const download = readFileSync(join(root, notebook)).toString('base64')
  writeFileSync(join(pages, 'public', `${demo}.html`),
    html.replaceAll(`../${notebook}`, `data:application/octet-stream;base64,${download}`))

  for (const name of illustrations) {
    copyFileSync(join(root, 'docs/assets', name), join(pages, 'public', name))
  }
  cpSync(join(root, 'benchmarks/tabarena/results'), join(pages, 'public/plots'), {
    recursive: true,
    filter: path => statSync(path).isDirectory() || path.endsWith('.svg'),
  })
  for (const [file, { text, source }] of sources) {
    const dest = join(pages, file)
    const [path, region] = source.split('#')
    const original = join(root, path)
    if (!statSync(original).isFile()) throw new Error(`Expected a Markdown file at ${source}`)
    mkdirSync(dirname(dest), { recursive: true })
    const include = relative(dirname(dest), original).replaceAll('\\', '/')
    // A named region shares the guide's content but needs its own page heading.
    const heading = region ? `# ${text}\n\n` : ''
    const section = region ? `#${region}` : ''
    writeFileSync(dest, `${heading}<!--@include: ${include}${section}-->\n`)
  }
}

export function sourceLink(file: string) {
  return `${repository}/blob/main/${sources.get(file)?.source ?? 'website/.vitepress/index.md'}`
}

// Resolve links relative to the GitHub source, before VitePress adds the Pages base.
export function resolveLink(file: string, href: string) {
  const source = sources.get(file)?.source
  if (!source || /^(?:[a-z]+:|[/#])/i.test(href)) return href

  const [path, fragment] = href.split('#')
  const target = posix.join(posix.dirname(source), path)
  const hash = fragment ? `#${fragment}` : ''
  const section = fragment && routes.get(target + hash)
  if (section) return section
  if (target === 'README.md' && fragment === 'quickstart') return '/quickstart.html'
  if (target === 'README.md' && fragment === 'pretrain-and-fine-tune-models') {
    return '/quickstart.html#train-from-scratch'
  }
  const route = routes.get(target)
  if (route) return route + hash
  if (posix.dirname(target) === 'docs/assets' && illustrations.includes(posix.basename(target))) {
    return '/' + posix.basename(target) + hash
  }
  const directory = statSync(join(root, target)).isDirectory()
  if (target.startsWith('benchmarks/tabarena/results/') && target.endsWith('.svg')) {
    return target.replace('benchmarks/tabarena/results/', '/plots/') + hash
  }
  return `${repository}/${directory ? 'tree' : 'blob'}/main/${target}${hash}`
}
