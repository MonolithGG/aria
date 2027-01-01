import { useEffect, useRef, useState } from 'react'
import { Gauge } from 'lucide-react'
import type { Translate } from './i18n'

function fmt(value: number): string {
  return Math.max(0, Math.round(value)).toLocaleString()
}

export default function ContextMonitor({
  used,
  capacity,
  percent,
  warn,
  promptTokens,
  completionTokens,
  draftTokens,
  actual,
  contextWarn,
  t,
}: {
  used: number
  capacity: number
  percent: number
  warn: boolean
  promptTokens: number | null
  completionTokens: number | null
  draftTokens: number
  actual: boolean
  contextWarn: number
  t: Translate
}) {
  const [open, setOpen] = useState(false)
  const rootRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    function onPointerDown(event: PointerEvent) {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false)
    }
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') setOpen(false)
    }
    document.addEventListener('pointerdown', onPointerDown)
    document.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('pointerdown', onPointerDown)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [open])

  const remaining = Math.max(0, capacity - used)
  const clamped = Math.max(0, Math.min(100, percent))

  return (
    <div className="chat-context-monitor" ref={rootRef}>
      <button
        type="button"
        className={`chat-context-trigger ${warn ? 'is-warn' : ''}`}
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        title={t('contextMonitor')}
      >
        <Gauge size={14} />
        <span className="chat-context-numbers">
          {fmt(used)} <span>/ {fmt(capacity)}</span>
        </span>
        <span className="chat-context-ring" aria-hidden="true">
          <i style={{ width: clamped + '%' }} />
        </span>
      </button>

      {open && (
        <div className="chat-context-popover">
          <div className="chat-context-popover-head">
            <span>{t('contextMonitor')}</span>
            <strong className={warn ? 'is-warn' : ''}>{Math.round(percent)}%</strong>
          </div>
          <div className="chat-context-bar" aria-hidden="true">
            <i style={{ width: clamped + '%' }} />
          </div>
          {warn && (
            <div className="chat-context-warning">
              {percent >= 100 ? t('contextFull') : t('contextWarning', { percent: Math.round(percent) })}
            </div>
          )}
          <div className="chat-context-rows">
            <div><span>{t('contextUsed')}</span><strong>{fmt(used)}</strong></div>
            <div><span>{t('contextRemaining')}</span><strong>{fmt(remaining)}</strong></div>
            <div><span>{t('contextCapacity')}</span><strong>{fmt(capacity)}</strong></div>
            <div><span>{t('promptTokens')}</span><strong>{promptTokens == null ? '—' : fmt(promptTokens)}</strong></div>
            <div><span>{t('completionTokens')}</span><strong>{completionTokens == null ? '—' : fmt(completionTokens)}</strong></div>
            <div><span>{t('contextDraft')}</span><strong>{fmt(draftTokens)}</strong></div>
          </div>
          <div className="chat-context-foot">
            {actual ? t('actual') : t('contextEstimate')} · {t('contextWarn')} {contextWarn}%
          </div>
        </div>
      )}
    </div>
  )
}
