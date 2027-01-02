import { useEffect, useMemo, useRef, useState } from 'react'
import { Check, ChevronDown, Cpu, LoaderCircle, Search } from 'lucide-react'
import type { ModelInfo } from './types'
import { resolveThinkingMode } from './types'
import { thinkingModeKey, type Translate } from './i18n'

type MenuPosition = {
  left: number
  width: number
  maxHeight: number
  top?: number
  bottom?: number
}

export default function ModelPicker({
  models,
  activeModel,
  switching,
  busy,
  thinkingValue,
  onSelect,
  onThinking,
  t,
}: {
  models: ModelInfo[]
  activeModel: ModelInfo | null
  switching: boolean
  busy: boolean
  thinkingValue: string
  onSelect: (model: ModelInfo) => void
  onThinking: (mode: string) => void
  t: Translate
}) {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const [menuPosition, setMenuPosition] = useState<MenuPosition | null>(null)
  const rootRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    function updatePosition() {
      const rect = rootRef.current?.getBoundingClientRect()
      if (!rect) return
      const vw = window.innerWidth
      const vh = window.innerHeight
      const gap = 10
      const margin = 12
      const width = Math.min(600, vw - margin * 2)
      const spaceAbove = rect.top - gap - margin
      const spaceBelow = vh - rect.bottom - gap - margin
      const openAbove = spaceAbove >= 260 || spaceAbove >= spaceBelow
      const maxHeight = Math.max(180, Math.min(480, openAbove ? spaceAbove : spaceBelow))
      const left = Math.min(Math.max(margin, rect.right - width), vw - width - margin)
      if (openAbove) {
        setMenuPosition({ left, width, maxHeight, bottom: vh - rect.top + gap })
      } else {
        setMenuPosition({ left, width, maxHeight, top: rect.bottom + gap })
      }
    }
    updatePosition()
    window.addEventListener('resize', updatePosition)
    window.addEventListener('scroll', updatePosition, true)
    return () => {
      window.removeEventListener('resize', updatePosition)
      window.removeEventListener('scroll', updatePosition, true)
    }
  }, [open])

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

  const groups = useMemo(() => {
    const normalized = query.trim().toLowerCase()
    const filtered = models.filter((model) => {
      if (!normalized) return true
      return (
        model.label.toLowerCase().includes(normalized) ||
        model.family_label.toLowerCase().includes(normalized) ||
        model.mode.toLowerCase().includes(normalized)
      )
    })
    const map = new Map<string, { label: string; items: ModelInfo[] }>()
    for (const model of filtered) {
      const group = map.get(model.family) ?? { label: model.family_label, items: [] }
      group.items.push(model)
      map.set(model.family, group)
    }
    return [...map.values()]
  }, [models, query])

  const capability = activeModel?.thinking
  const thinkingSupported = Boolean(capability?.supported && capability.modes?.length)
  const activeThinking = resolveThinkingMode(thinkingValue, activeModel)
  const triggerLabel = activeModel
    ? activeModel.label + (thinkingSupported && activeThinking !== 'off' ? ` · ${t(thinkingModeKey(activeThinking))}` : '')
    : t('loading')

  return (
    <div className="chat-model-picker" ref={rootRef}>
      <button
        type="button"
        className="chat-model-trigger"
        onClick={() => { setOpen((value) => { if (value) setQuery(''); return !value }); }}
        aria-haspopup="dialog"
        aria-expanded={open}
        disabled={switching}
        title={t('selectModel')}
      >
        {switching ? <LoaderCircle size={13} className="chat-spin" /> : <Cpu size={13} />}
        <span className="chat-model-trigger-label">{triggerLabel}</span>
        <ChevronDown size={13} className={open ? 'chat-chevron-open' : ''} />
      </button>

      {open && menuPosition && (
        <div
          className="chat-model-menu"
          role="dialog"
          aria-label={t('selectModelTitle')}
          style={{
            left: menuPosition.left,
            width: menuPosition.width,
            maxHeight: menuPosition.maxHeight,
            top: menuPosition.top,
            bottom: menuPosition.bottom,
          }}
        >
          <div className="chat-menu-models">
            <label className="chat-model-search">
              <Search size={14} />
              <input
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder={t('searchModels')}
                autoFocus
              />
            </label>

            <div className="chat-model-menu-list">
              {groups.length === 0 && <div className="chat-model-empty">{t('noModels')}</div>}
              {groups.map((group) => (
                <div key={group.label} className="chat-model-group">
                  <div className="chat-model-group-title">{group.label}</div>
                  {group.items.map((model) => {
                    const active = model.id === activeModel?.id
                    return (
                      <button
                        key={model.id}
                        type="button"
                        role="option"
                        aria-selected={active}
                        className={`chat-model-option ${active ? 'is-active' : ''}`}
                        onClick={() => {
                          if (!active) onSelect(model)
                          setOpen(false)
                        }}
                        disabled={switching || busy}
                      >
                        <span className="chat-model-option-main">
                          <span className="chat-model-option-title">
                            {model.model_label}
                            <span className="chat-model-option-mode">{model.mode}</span>
                          </span>
                          <span className="chat-model-option-meta">
                            {model.context_length.toLocaleString()} tokens · {model.size_mb.toLocaleString()} MB · {model.chat ? t('chatCapable') : t('completionOnly')}
                          </span>
                        </span>
                        {active && <Check size={15} className="chat-model-check" />}
                      </button>
                    )
                  })}
                </div>
              ))}
            </div>
          </div>

          {thinkingSupported && capability && (
            <div className="chat-menu-thinking">
              <div className="chat-menu-thinking-head">{t('thinking')}</div>
              <div className="chat-thinking-options" role="listbox" aria-label={t('thinking')}>
                {capability.modes.map((mode) => {
                  const selected = mode === activeThinking
                  return (
                    <button
                      key={mode}
                      type="button"
                      role="option"
                      aria-selected={selected}
                      className={`chat-thinking-option ${selected ? 'is-active' : ''}`}
                      onClick={() => onThinking(mode)}
                    >
                      {t(thinkingModeKey(mode))}
                    </button>
                  )
                })}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
