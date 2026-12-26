import { defineConfig } from 'vitepress'
import { createRequire } from 'node:module'
import { demo, modelCoverage, preparePages, repository, resolveLink, sidebar, site, sources } from './pages.mts'

preparePages()

const { default: math } = createRequire(import.meta.url)('@vscode/markdown-it-katex')
const title = 'TabKit — A Unified PyTorch Framework for Tabular Foundation Models'
const description = 'Train, fine-tune, run and benchmark TabPFN, TabICL, Kumo, Lattice and other tabular foundation models with one Python API.'
const base = new URL(site).pathname
const image = site + 'tabkit-icon.png'

export default defineConfig({
  title: 'TabKit',
  description,
  base,
  srcDir: '.pages',
  srcExclude: ['public/**'],
  outDir: '../site',
  // VitePress 1 uses an absolute URL for its search index during hot reload.
  vite: { resolve: { alias: { '/@localSearchIndex': '@localSearchIndex' } } },
  head: [['link', { rel: 'icon', type: 'image/svg+xml', href: base + 'tabkit-icon.svg' }]],
  sitemap: {
    hostname: site,
    transformItems: items => [...items, { url: demo + '.html' }],
  },
  transformPageData(page) {
    const file = page.relativePath
    const entry = sources.get(file)
    const home = file === 'index.md'
    if (!entry && !home) return
    const canonical = site + file.replace(/(^|\/)index\.md$/, '$1').replace(/\.md$/, '.html')
    page.frontmatter.source = `${repository}/blob/main/${entry?.source ?? 'website/.vitepress/index.md'}`
    page.title = home ? title : entry?.title ?? page.title
    page.titleTemplate = !page.title.includes('TabKit')
    page.description = entry?.description ?? description
    const label = page.title + (page.titleTemplate ? ' | TabKit' : '')
    page.frontmatter.head = [
      ...(page.frontmatter.head ?? []),
      ['link', { rel: 'canonical', href: canonical }],
      ['link', { rel: 'alternate', type: home ? 'text/plain' : 'text/markdown', href: site + (home ? 'llms.txt' : 'markdown/' + file) }],
      ['meta', { property: 'og:type', content: home ? 'website' : 'article' }],
      ['meta', { property: 'og:site_name', content: 'TabKit' }],
      ['meta', { property: 'og:url', content: canonical }],
      ['meta', { property: 'og:title', content: label }],
      ['meta', { property: 'og:description', content: page.description }],
      ['meta', { property: 'og:image', content: image }],
      ['meta', { property: 'og:image:alt', content: 'TabKit logo' }],
      ['meta', { name: 'twitter:card', content: 'summary' }],
    ]
    if (home) {
      page.frontmatter.coverage = modelCoverage()
      page.frontmatter.head.push(['script', { type: 'application/ld+json' }, JSON.stringify({
        '@context': 'https://schema.org',
        '@type': 'SoftwareSourceCode',
        name: 'TabKit', description, url: site, image,
        codeRepository: repository,
        programmingLanguage: 'Python',
        runtimePlatform: 'Python 3.12+ and PyTorch 2.9+',
        author: { '@type': 'Organization', name: 'TabKit Team', url: repository },
        license: repository + '/blob/main/LICENSE',
        sameAs: ['https://pypi.org/project/tfmkit/', 'https://pypi.org/project/tabkit-tfm/'],
      })])
    }
  },
  themeConfig: {
    logo: '/tabkit-icon.svg',
    sidebar,
    nav: [
      { text: 'Tutorials', link: '/examples.html#tutorials' },
      { text: 'Models', link: '/models.html' },
      { text: 'FAQ', link: '/faq.html' },
    ],
    outline: { level: [2, 3] },
    search: {
      provider: 'local',
      options: { translations: { button: { buttonText: 'Search docs', buttonAriaLabel: 'Search docs' } } },
    },
    socialLinks: [{ icon: 'github', link: repository }],
    editLink: { pattern: page => page.frontmatter.source, text: 'View source on GitHub' },
    footer: {
      message: `<a href="${repository}">TabKit</a> · LAMDA-Tabular · <a href="${repository}/blob/main/LICENSE">Apache 2.0</a> · <a href="${base}llms.txt">Markdown index</a>`,
    },
  },
  markdown: {
    config(md) {
      md.use(math, { output: 'mathml', throwOnError: true })
      md.core.ruler.after('inline', 'repository-links', state => {
        for (const block of state.tokens) {
          for (const token of block.children ?? []) {
            if (token.type !== 'link_open' && token.type !== 'image') continue
            const key = token.type === 'image' ? 'src' : 'href'
            const url = token.attrGet(key)
            if (url) token.attrSet(key, resolveLink(state.env.relativePath, url))
          }
        }
      })
    },
  },
})
