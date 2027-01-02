import { useEffect, useRef, useState } from 'react'
import { Brain, Check, ChevronDown } from 'lucide-react'
import type { ModelInfo } from './types'
import { resolveThinkingMode } from './types'
import { thinkingModeKey, type Translate } from './i18n'

export default function ThinkingPicker({
  model,
  value,
  onChange,
  t,
}: {
  model: ModelInfo | null
  value: string
  onChange: (mode: string) => void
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

  const capability = model?.thinking
  if (!capability?.supported || !capability.modes?.length) return null
  const active = resolveThinkingMode(value, model)
  const modes = capability.modes

  return (
    <div className="chat-thinking-picker" ref={rootRef}>
      <button
        type="button"
        className="chat-thinking-trigger"
        onClick={() => setOpen((current) => !current)}
        aria-haspopup="listbox"
        aria-expanded={open}
        title={t('thinking')}
      >
        <Brain size={14} />
        <span className="chat-thinking-trigger-label">{t(thinkingModeKey(active))}</span>
        <ChevronDown size={13} className={open ? 'chat-chevron-open' : ''} />
      </button>

      {open && (
        <div className="chat-thinking-menu" role="listbox" aria-label={t('thinking')}>
          <div className="chat-thinking-menu-head">{t('thinking')}</div>
          <div className="chat-thinking-menu-list">
            {modes.map((mode) => {
              const selected = mode === active
              return (
                <button
                  key={mode}
                  type="button"
                  role="option"
                  aria-selected={selected}
                  className={`chat-thinking-option ${selected ? 'is-active' : ''}`}
                  onClick={() => {
                    onChange(mode)
                    setOpen(false)
                  }}
                >
                  <span>{t(thinkingModeKey(mode))}</span>
                  {selected && <Check size={14} className="chat-model-check" />}
                </button>
              )
            })}
          </div>
        </div>
      )}
    </div>
  )
}
