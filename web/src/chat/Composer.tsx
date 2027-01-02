import type { ReactNode } from 'react'
import { ArrowUp, Square } from 'lucide-react'
import type { ModelInfo } from './types'
import type { Translate } from './i18n'

export default function Composer({
  value,
  onChange,
  onSend,
  onStop,
  streaming,
  disabled,
  ready,
  sendOnEnter,
  placeholder,
  activeModel,
  contextWarning,
  contextFull,
  contextPercent,
  menu,
  t,
}: {
  value: string
  onChange: (value: string) => void
  onSend: () => void
  onStop: () => void
  streaming: boolean
  disabled: boolean
  ready: boolean
  sendOnEnter: boolean
  placeholder: string
  activeModel: ModelInfo | null
  contextWarning: boolean
  contextFull: boolean
  contextPercent: number
  menu?: ReactNode
  t: Translate
}) {
  function submit() {
    if (!streaming && !disabled && value.trim()) onSend()
  }

  return (
    <div className="chat-composer-wrap">
      {activeModel && !activeModel.chat && (
        <div className="chat-base-notice">{t('completionNotice')}</div>
      )}
      {(contextWarning || contextFull) && (
        <div className="chat-context-warning-banner">
          {contextFull ? t('contextFull') : t('contextWarning', { percent: Math.round(contextPercent) })}
        </div>
      )}
      <div className={`chat-composer ${streaming ? 'is-streaming' : ''} ${disabled ? 'is-disabled' : ''}`}>
        <textarea
          value={value}
          onChange={(event) => onChange(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter') {
              const wantsSend = sendOnEnter ? !event.shiftKey : event.ctrlKey || event.metaKey
              if (wantsSend && !event.nativeEvent.isComposing) {
                event.preventDefault()
                submit()
              }
            }
          }}
          placeholder={placeholder}
          rows={1}
          disabled={disabled || !ready}
          aria-label={placeholder}
        />
        {menu}
        {streaming ? (
          <button type="button" className="chat-send-btn is-stop" onClick={onStop} aria-label={t('stop')} title={t('stop')}>
            <Square size={13} fill="currentColor" />
          </button>
        ) : (
          <button
            type="button"
            className="chat-send-btn"
            onClick={submit}
            disabled={disabled || !ready || !value.trim()}
            aria-label={t('send')}
            title={t('send')}
          >
            <ArrowUp size={17} />
          </button>
        )}
      </div>
    </div>
  )
}
