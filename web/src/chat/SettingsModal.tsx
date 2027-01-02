import { useEffect, useState } from 'react'
import { Database, Download, Gauge, Globe, Info, RotateCcw, Settings as SettingsIcon, SlidersHorizontal, Trash2, X, Check } from 'lucide-react'
import { defaultSettings, resolveThinkingMode, type AriaStatus, type ModelInfo, type Settings } from './types'
import { makeTranslator, thinkingModeKey } from './i18n'

type Tab = 'general' | 'generation' | 'context' | 'data' | 'about'

function Toggle({ checked, onChange, label }: { checked: boolean; onChange: (value: boolean) => void; label: string }) {
  return (
    <div className="chat-setting-row">
      <strong>{label}</strong>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={label}
        className={`chat-toggle ${checked ? 'is-on' : ''}`}
        onClick={() => onChange(!checked)}
      >
        <span />
      </button>
    </div>
  )
}

function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  format,
}: {
  label: string
  value: number
  min: number
  max: number
  step: number
  onChange: (value: number) => void
  format?: (value: number) => string
}) {
  return (
    <div className="chat-setting-block">
      <div className="chat-setting-block-head">
        <strong>{label}</strong>
        <span className="chat-setting-value">{format ? format(value) : value}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(event) => onChange(Number(event.target.value))} aria-label={label} />
    </div>
  )
}

export default function SettingsModal({
  settings,
  onClose,
  onSave,
  onClearAll,
  onExportAll,
  activeModel,
  status,
  modelCount,
}: {
  settings: Settings
  onClose: () => void
  onSave: (settings: Settings) => void
  onClearAll: () => void
  onExportAll: () => void
  activeModel: ModelInfo | null
  status: AriaStatus
  modelCount: number
}) {
  const [draft, setDraft] = useState<Settings>(settings)
  const [tab, setTab] = useState<Tab>('general')

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') onClose()
    }
    document.addEventListener('keydown', onKeyDown)
    return () => document.removeEventListener('keydown', onKeyDown)
  }, [onClose])

  const td = makeTranslator(draft.language)
  const update = <K extends keyof Settings>(key: K, value: Settings[K]) => setDraft((current) => ({ ...current, [key]: value }))

  const tabs: Array<{ id: Tab; label: string; icon: typeof SettingsIcon }> = [
    { id: 'general', label: td('general'), icon: SettingsIcon },
    { id: 'generation', label: td('generation'), icon: SlidersHorizontal },
    { id: 'context', label: td('contextSettings'), icon: Gauge },
    { id: 'data', label: td('data'), icon: Database },
    { id: 'about', label: td('about'), icon: Info },
  ]

  return (
    <div className="chat-modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose() }}>
      <div className="chat-modal chat-settings-modal" role="dialog" aria-modal="true" aria-label={td('settings')}>
        <div className="chat-modal-head">
          <h2>{td('settings')}</h2>
          <button type="button" className="chat-icon-btn" onClick={onClose} aria-label={td('close')}>
            <X size={17} />
          </button>
        </div>

        <div className="chat-settings-body">
          <div className="chat-settings-nav" role="tablist" aria-label={td('settings')}>
            {tabs.map((item) => {
              const Icon = item.icon
              return (
                <button key={item.id} type="button" role="tab" aria-selected={tab === item.id} className={tab === item.id ? 'is-active' : ''} onClick={() => setTab(item.id)}>
                  <Icon size={14} />
                  {item.label}
                </button>
              )
            })}
          </div>

          <div className="chat-settings-content">
            {tab === 'general' && (
              <>
                <div className="chat-setting-row">
                  <strong>{td('language')}</strong>
                  <label className="chat-select-wrap">
                    <Globe size={13} />
                    <select value={draft.language} onChange={(event) => update('language', event.target.value as Settings['language'])} aria-label={td('language')}>
                      <option value="pt">{td('portuguese')}</option>
                      <option value="en">{td('english')}</option>
                    </select>
                  </label>
                </div>
                <Toggle checked={draft.sendOnEnter} onChange={(value) => update('sendOnEnter', value)} label={td('sendOnEnter')} />
                <Toggle checked={draft.streaming} onChange={(value) => update('streaming', value)} label={td('streaming')} />
                <Toggle checked={draft.showTimings} onChange={(value) => update('showTimings', value)} label={td('showTimings')} />
                <Toggle checked={draft.showReasoning} onChange={(value) => update('showReasoning', value)} label={td('showReasoning')} />
                <Toggle checked={draft.compact} onChange={(value) => update('compact', value)} label={td('compact')} />
              </>
            )}

            {tab === 'generation' && (
              <>
                <Slider label={td('temperature')} value={draft.temperature} min={0} max={2} step={0.05} onChange={(value) => update('temperature', value)} format={(value) => value.toFixed(2)} />
                <Slider label={td('minP')} value={draft.min_p} min={0} max={1} step={0.01} onChange={(value) => update('min_p', value)} format={(value) => value.toFixed(2)} />
                <Slider label={td('repetitionPenalty')} value={draft.repetition_penalty} min={1} max={2} step={0.05} onChange={(value) => update('repetition_penalty', value)} format={(value) => value.toFixed(2)} />
                <Slider label={td('repetitionWindow')} value={draft.repetition_window} min={0} max={64} step={1} onChange={(value) => update('repetition_window', value)} format={(value) => String(value)} />
                <div className="chat-setting-block">
                  <div className="chat-setting-block-head">
                    <strong>{td('maxTokens')}</strong>
                    <span className="chat-setting-value">{draft.max_tokens === 0 ? td('unlimited') : draft.max_tokens}</span>
                  </div>
                  <input className="chat-number-input" type="number" min={0} max={32768} step={64} value={draft.max_tokens} onChange={(event) => update('max_tokens', Math.max(0, Math.min(32768, Number(event.target.value) || 0)))} aria-label={td('maxTokens')} />
                </div>
                <div className="chat-setting-block">
                  <strong>{td('systemPrompt')}</strong>
                  <textarea className="chat-system-prompt" rows={3} value={draft.system_prompt} onChange={(event) => update('system_prompt', event.target.value)} placeholder={td('systemPromptPlaceholder')} aria-label={td('systemPrompt')} />
                </div>
                {(() => {
                  const capability = activeModel?.thinking
                  const supported = Boolean(capability?.supported && capability.modes?.length)
                  const modes = supported ? capability!.modes : []
                  const current = supported ? resolveThinkingMode(draft.thinking, activeModel) : 'off'
                  return (
                    <>
                      <div className="chat-setting-block">
                        <div className="chat-setting-block-head">
                          <strong>{td('thinking')}</strong>
                          <span className="chat-setting-value">{td(thinkingModeKey(current))}</span>
                        </div>
                        <select
                          className="chat-thinking-select"
                          value={current}
                          disabled={!supported}
                          onChange={(event) => update('thinking', event.target.value)}
                          aria-label={td('thinking')}
                        >
                          {supported
                            ? modes.map((mode) => <option key={mode} value={mode}>{td(thinkingModeKey(mode))}</option>)
                            : <option value="off">{td('thinkingOff')}</option>}
                        </select>
                        {!supported && <p className="chat-setting-hint">{td('thinkingUnsupported')}</p>}
                      </div>
                      {supported && capability?.preserve && (
                        <Toggle
                          checked={draft.preserve_thinking ?? activeModel?.thinking?.preserve_default ?? true}
                          onChange={(value) => update('preserve_thinking', value)}
                          label={td('preserveThinking')}
                        />
                      )}
                    </>
                  )
                })()}
              </>
            )}

            {tab === 'context' && (
              <>
                <Slider label={td('contextWarn')} value={draft.context_warn} min={50} max={95} step={5} onChange={(value) => update('context_warn', value)} format={(value) => value + '%'} />
                <div className="chat-info-card">
                  <div><span>{td('activeModel')}</span><strong>{activeModel?.label ?? '—'}</strong></div>
                  <div><span>{td('contextCapacity')}</span><strong>{activeModel ? activeModel.context_length.toLocaleString() : '—'} tokens</strong></div>
                </div>
              </>
            )}

            {tab === 'data' && (
              <>
                <p className="chat-settings-note">{td('dataDesc')}</p>
                <div className="chat-data-actions">
                  <button type="button" className="chat-text-btn" onClick={onExportAll}><Download size={14} /> {td('exportAll')}</button>
                  <button type="button" className="chat-text-btn is-danger" onClick={onClearAll}><Trash2 size={14} /> {td('clearAllChats')}</button>
                </div>
                <div className="chat-info-card">
                  <div><span>{td('database')}</span><strong>SQLite · data/aria-chat.db</strong></div>
                  <div><span>{td('models')}</span><strong>{modelCount}</strong></div>
                </div>
              </>
            )}

            {tab === 'about' && (
              <>
                <p className="chat-settings-note">{td('aboutDesc')}</p>
                <div className="chat-info-card">
                  <div><span>{td('apiStatus')}</span><strong>{status.status === 'ready' ? td('online') : status.status}</strong></div>
                  <div><span>{td('activeModel')}</span><strong>{activeModel?.label ?? '—'}</strong></div>
                </div>
                <div className="chat-about-links">
                  <a href="https://github.com/MonolithGG/aria" target="_blank" rel="noreferrer">Aria</a>
                  <a href="https://github.com/MonolithGG/duna" target="_blank" rel="noreferrer">Duna</a>
                  <a href="/">{td('backToSite')}</a>
                </div>
              </>
            )}
          </div>
        </div>

        <div className="chat-modal-foot">
          <button type="button" className="chat-ghost-btn" onClick={() => setDraft({ ...defaultSettings, language: draft.language })}>
            <RotateCcw size={13} />
            {td('resetSettings')}
          </button>
          <div className="chat-modal-foot-right">
            <button type="button" className="chat-ghost-btn" onClick={onClose}>{td('cancel')}</button>
            <button type="button" className="button compact primary" onClick={() => { onSave(draft); onClose() }}>
              <Check size={14} />
              {td('save')}
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
