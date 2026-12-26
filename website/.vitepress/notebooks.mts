import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import sanitize from 'sanitize-html'

type Text = string | string[]
type Output = { output_type: string; text?: Text; data?: Record<string, Text> }
type Cell = { cell_type: string; source: Text; outputs?: Output[] }

const text = (s: Text = '') => (Array.isArray(s) ? s.join('') : s).trimEnd()

// Use saved outputs only. A documentation build never executes notebook code.
export function renderNotebook(bytes: Buffer, slug: string, publicDir: string) {
  const { cells }: { cells: Cell[] } = JSON.parse(bytes.toString('utf8'))
  const parts: string[] = []
  let figure = 0
  let section = ''
  for (const cell of cells) {
    const source = text(cell.source)
    if (cell.cell_type === 'markdown') {
      parts.push(source)
      section = source.match(/^##+ (.+)/m)?.[1] ?? section
      continue
    }
    if (cell.cell_type !== 'code') continue
    parts.push('```python\n' + source + '\n```')
    for (const output of cell.outputs ?? []) {
      const data = output.data ?? {}
      if (output.output_type === 'error') throw new Error(`Saved error in ${slug}`)
      if (data['image/png']) {
        const name = `${slug}-${++figure}.png`
        mkdirSync(join(publicDir, 'figures'), { recursive: true })
        writeFileSync(join(publicDir, 'figures', name), Buffer.from(text(data['image/png']), 'base64'))
        parts.push(`![${section} — figure ${figure}](/figures/${name})`)
      } else if (data['text/html'] && /<table\b/i.test(text(data['text/html']))) {
        // Keep pandas headers and multi-index tables, discard CSS and active content.
        const table = sanitize(text(data['text/html']), {
          allowedTags: ['table', 'thead', 'tbody', 'tr', 'th', 'td'],
          allowedAttributes: { th: ['colspan', 'rowspan'], td: ['colspan', 'rowspan'] },
        })
        parts.push(`<div v-pre>${table.trim()}</div>`)
      } else {
        const value = text(output.text ?? data['text/plain'])
        if (value) parts.push('```text\n' + value + '\n```')
      }
    }
  }
  return parts.join('\n\n') + '\n'
}
