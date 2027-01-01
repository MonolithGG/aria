import { useState, type ReactNode } from 'react'
import { Check, Copy } from 'lucide-react'

function renderInline(text: string, depth = 0): ReactNode[] {
  if (!text) return []
  if (depth > 3) return [text]
  const nodes: ReactNode[] = []
  const pattern = /(`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\n]+\*|\[[^\]\n]+\]\((https?:\/\/[^\s)]+)\))/g
  let last = 0
  let match: RegExpExecArray | null
  let index = 0
  while ((match = pattern.exec(text)) !== null) {
    if (match.index > last) nodes.push(text.slice(last, match.index))
    const token = match[0]
    if (token.startsWith('`') && token.endsWith('`') && token.length > 2) {
      nodes.push(<code key={index++}>{token.slice(1, -1)}</code>)
    } else if (token.startsWith('**') && token.endsWith('**') && token.length > 4) {
      nodes.push(<strong key={index++}>{renderInline(token.slice(2, -2), depth + 1)}</strong>)
    } else if (token.startsWith('*') && token.endsWith('*') && token.length > 2) {
      nodes.push(<em key={index++}>{renderInline(token.slice(1, -1), depth + 1)}</em>)
    } else if (token.startsWith('[')) {
      const linkMatch = /^\[([^\]]+)\]\(((https?:\/\/)[^\s)]+)\)$/.exec(token)
      if (linkMatch) {
        nodes.push(
          <a key={index++} href={linkMatch[2]} target="_blank" rel="noreferrer">
            {linkMatch[1]}
          </a>,
        )
      } else {
        nodes.push(token)
      }
    } else {
      nodes.push(token)
    }
    last = match.index + token.length
  }
  if (last < text.length) nodes.push(text.slice(last))
  return nodes
}

function CodeBlock({ language, code }: { language: string; code: string }) {
  const [copied, setCopied] = useState(false)
  async function copy() {
    try {
      await navigator.clipboard.writeText(code)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1500)
    } catch {
      // ignore
    }
  }
  return (
    <div className="chat-code">
      <div className="chat-code-head">
        <span>{language || 'text'}</span>
        <button type="button" onClick={copy} aria-label="Copy code" title="Copy code">
          {copied ? <Check size={13} /> : <Copy size={13} />}
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre>
        <code>{code}</code>
      </pre>
    </div>
  )
}

type Block =
  | { kind: 'code'; language: string; code: string }
  | { kind: 'heading'; level: number; text: string }
  | { kind: 'paragraph'; text: string }
  | { kind: 'list'; ordered: boolean; items: string[] }
  | { kind: 'quote'; text: string }

function parseBlocks(source: string): Block[] {
  const lines = source.replace(/\r\n/g, '\n').split('\n')
  const blocks: Block[] = []
  let paragraph: string[] = []
  let list: { ordered: boolean; items: string[] } | null = null
  let quote: string[] = []

  function flushParagraph() {
    if (paragraph.length) {
      blocks.push({ kind: 'paragraph', text: paragraph.join('\n') })
      paragraph = []
    }
  }
  function flushList() {
    if (list) {
      blocks.push({ kind: 'list', ordered: list.ordered, items: list.items })
      list = null
    }
  }
  function flushQuote() {
    if (quote.length) {
      blocks.push({ kind: 'quote', text: quote.join('\n') })
      quote = []
    }
  }
  function flushAll() {
    flushParagraph()
    flushList()
    flushQuote()
  }

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]
    const fence = /^```(.*)$/.exec(line.trimStart())
    if (fence) {
      flushAll()
      const language = fence[1].trim()
      const codeLines: string[] = []
      i++
      while (i < lines.length && !lines[i].trimStart().startsWith('```')) {
        codeLines.push(lines[i])
        i++
      }
      blocks.push({ kind: 'code', language, code: codeLines.join('\n') })
      continue
    }
    if (!line.trim()) {
      flushAll()
      continue
    }
    const heading = /^(#{1,4})\s+(.+)$/.exec(line)
    if (heading) {
      flushAll()
      blocks.push({ kind: 'heading', level: heading[1].length, text: heading[2] })
      continue
    }
    const quoteMatch = /^>\s?(.*)$/.exec(line)
    if (quoteMatch) {
      flushParagraph()
      flushList()
      quote.push(quoteMatch[1])
      continue
    }
    const unordered = /^\s*[-*•]\s+(.+)$/.exec(line)
    const ordered = /^\s*\d+[.)]\s+(.+)$/.exec(line)
    if (unordered || ordered) {
      flushParagraph()
      flushQuote()
      const isOrdered = Boolean(ordered)
      if (!list || list.ordered !== isOrdered) {
        flushList()
        list = { ordered: isOrdered, items: [] }
      }
      list.items.push((unordered ? unordered[1] : ordered![1]).trim())
      continue
    }
    flushList()
    flushQuote()
    paragraph.push(line)
  }
  flushAll()
  return blocks
}

export default function Markdown({ text }: { text: string }) {
  const blocks = parseBlocks(text)
  return (
    <div className="chat-markdown">
      {blocks.map((block, i) => {
        if (block.kind === 'code') {
          return <CodeBlock key={i} language={block.language} code={block.code} />
        }
        if (block.kind === 'heading') {
          const Tag = ('h' + Math.min(4, Math.max(1, block.level + 1))) as 'h2' | 'h3' | 'h4' | 'h5'
          return <Tag key={i}>{renderInline(block.text)}</Tag>
        }
        if (block.kind === 'list') {
          const ListTag = block.ordered ? 'ol' : 'ul'
          return (
            <ListTag key={i}>
              {block.items.map((item, j) => (
                <li key={j}>{renderInline(item)}</li>
              ))}
            </ListTag>
          )
        }
        if (block.kind === 'quote') {
          return <blockquote key={i}>{renderInline(block.text)}</blockquote>
        }
        return (
          <p key={i}>
            {block.text.split('\n').map((line, j) => (
              <span key={j}>
                {renderInline(line)}
                {j < block.text.split('\n').length - 1 ? <br /> : null}
              </span>
            ))}
          </p>
        )
      })}
    </div>
  )
}
