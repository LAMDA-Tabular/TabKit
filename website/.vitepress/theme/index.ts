import { h } from 'vue'
import { useData, withBase, type Theme } from 'vitepress'
import DefaultTheme from 'vitepress/theme'
import './style.css'

export default {
  extends: DefaultTheme,
  Layout() {
    const { page } = useData()
    return h(DefaultTheme.Layout, null, {
      'doc-footer-before': () => h('a', {
        class: 'markdown-link',
        href: withBase('/markdown/' + page.value.relativePath),
        type: 'text/markdown',
      }, 'View as Markdown'),
    })
  },
} satisfies Theme
