import { useEffect, useMemo, useRef, useState } from 'react'
import { Check, ChevronDown, LoaderCircle, Search } from 'lucide-react'
import type { ModelInfo } from './types'
import type { Translate } from './i18n'

export default function ModelPicker({
  models,
  activeModel,
  switching,
  busy,
  onSelect,
  t,
}: {
  models: ModelInfo[]
  activeModel: ModelInfo | null
  switching: boolean
  busy: boolean
  onSelect: (model: ModelInfo) => void
  t: Translate
}) {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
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

  return (
    <div className="chat-model-picker" ref={rootRef}>
      <button
        type="button"
        className="chat-model-trigger"
        onClick={() => { setOpen((value) => { if (value) setQuery(''); return !value }); }}
        aria-haspopup="listbox"
        aria-expanded={open}
        disabled={switching || busy}
        title={t('selectModel')}
      >
        {switching && <LoaderCircle size={14} className="chat-spin" />}
        <span className="chat-model-trigger-label">{activeModel ? activeModel.label : t('loading')}</span>
        <ChevronDown size={14} className={open ? 'chat-chevron-open' : ''} />
      </button>

      {open && (
        <div className="chat-model-menu" role="listbox" aria-label={t('selectModelTitle')}>
          <div className="chat-model-menu-head">{t('models')}</div>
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
      )}
    </div>
  )
}
