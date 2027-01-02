import { useEffect, useRef, useState } from 'react'
import { Check, Copy, RefreshCw } from 'lucide-react'
import Markdown from './Markdown'
import type { Message, Settings } from './types'
import type { Translate } from './i18n'

function formatNumber(value: number | undefined, digits = 0): string {
  if (value == null || !Number.isFinite(value)) return '—'
  return value.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits })
}

function MessageItem({
  message,
  isLast,
  streaming,
  settings,
  onRegenerate,
  canRegenerate,
  t,
}: {
  message: Message
  isLast: boolean
  streaming: boolean
  settings: Settings
  onRegenerate: () => void
  canRegenerate: boolean
  t: Translate
}) {
  const [copied, setCopied] = useState(false)
  const isAssistant = message.role === 'assistant'
  const timings = message.meta?.timings
  const isStreamingHere = streaming && isLast && isAssistant

  async function copy() {
    try {
      await navigator.clipboard.writeText(message.content)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1500)
    } catch {
      // ignore
    }
  }

  return (
    <div className={`chat-message chat-message-${message.role} ${settings.compact ? 'is-compact' : ''}`}>
      {isAssistant && (
        <div className="chat-message-avatar" aria-hidden="true">
          <img src="/dunas-icon.svg" width={22} height={22} alt="" />
        </div>
      )}
      <div className="chat-message-body">
        {isAssistant && message.reasoning && settings.showReasoning && (
          <details className="chat-reasoning" open={!message.content && Boolean(message.reasoning)}>
            <summary>{t('reasoning')}</summary>
            <div className="chat-reasoning-body">{message.reasoning}</div>
          </details>
        )}

        <div className="chat-message-content">
          {isAssistant ? (
            <>
              {message.content ? <Markdown text={message.content} /> : isStreamingHere ? (
                <div className="chat-typing" aria-label={t('thinkingStatus')}>
                  <span /><span /><span />
                </div>
              ) : (
                <p className="chat-muted-text">{message.reasoning ? t('reasoningOnly') : t('assistantEmpty')}</p>
              )}
              {isStreamingHere && message.content && <span className="chat-cursor" aria-hidden="true" />}
            </>
          ) : (
            <p className="chat-user-text">{message.content}</p>
          )}
        </div>

        {isAssistant && !isStreamingHere && (
          <div className="chat-message-foot">
            {settings.showTimings && timings && (
              <span className="chat-message-meta">
                {timings.first_token_ms != null && <span>{formatNumber(timings.first_token_ms, 1)} ms</span>}
                {timings.decode_tps != null && <span>{formatNumber(timings.decode_tps, 1)} tok/s</span>}
              </span>
            )}
            {message.content && (
              <div className="chat-message-actions">
                <button type="button" className="chat-message-action" onClick={copy} title={t('copy')} aria-label={t('copy')}>
                  {copied ? <Check size={13} /> : <Copy size={13} />}
                </button>
                {canRegenerate && (
                  <button type="button" className="chat-message-action" onClick={onRegenerate} title={t('regenerate')} aria-label={t('regenerate')}>
                    <RefreshCw size={13} />
                  </button>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

export default function MessageList({
  messages,
  streaming,
  settings,
  onRegenerate,
  t,
}: {
  messages: Message[]
  streaming: boolean
  settings: Settings
  onRegenerate: () => void
  t: Translate
}) {
  const endRef = useRef<HTMLDivElement>(null)
  const containerRef = useRef<HTMLDivElement>(null)
  const autoScrollRef = useRef(true)

  useEffect(() => {
    const container = containerRef.current
    if (!container) return
    function onScroll() {
      const distance = container!.scrollHeight - container!.scrollTop - container!.clientHeight
      autoScrollRef.current = distance < 140
    }
    container.addEventListener('scroll', onScroll, { passive: true })
    return () => container.removeEventListener('scroll', onScroll)
  }, [])

  useEffect(() => {
    if (autoScrollRef.current) endRef.current?.scrollIntoView({ block: 'end' })
  }, [messages, streaming])

  const lastAssistantIndex = (() => {
    for (let i = messages.length - 1; i >= 0; i--) {
      if (messages[i].role === 'assistant') return i
    }
    return -1
  })()

  return (
    <div className="chat-messages" ref={containerRef}>
      <div className="chat-messages-inner">
        {messages.map((message, index) => (
          <MessageItem
            key={message.id ?? index}
            message={message}
            isLast={index === messages.length - 1}
            streaming={streaming}
            settings={settings}
            onRegenerate={onRegenerate}
            canRegenerate={index === lastAssistantIndex && !streaming && messages.slice(0, index).some((m) => m.role === 'user')}
            t={t}
          />
        ))}
        <div ref={endRef} />
      </div>
    </div>
  )
}
