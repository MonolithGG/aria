import { useEffect, useMemo, useRef, useState } from 'react'
import { Check, Globe, Pencil, Pin, Plus, Search, Settings, Trash2 as Trash, X } from 'lucide-react'
import type { ChatSummary, Language, ModelInfo } from './types'
import type { Translate } from './i18n'

function startOfDay(ts: number): number {
  const date = new Date(ts)
  date.setHours(0, 0, 0, 0)
  return date.getTime()
}

function groupChats(chats: ChatSummary[], t: Translate) {
  const now = Date.now()
  const todayStart = startOfDay(now)
  const yesterdayStart = todayStart - 86400000
  const weekStart = todayStart - 6 * 86400000
  const groups: Array<{ key: string; label: string; items: ChatSummary[] }> = [
    { key: 'pinned', label: t('pinned'), items: [] },
    { key: 'today', label: t('today'), items: [] },
    { key: 'yesterday', label: t('yesterday'), items: [] },
    { key: 'week', label: t('previous7'), items: [] },
    { key: 'older', label: t('older'), items: [] },
  ]
  for (const chat of chats) {
    if (chat.pinned) groups[0].items.push(chat)
    else if (chat.updated_at >= todayStart) groups[1].items.push(chat)
    else if (chat.updated_at >= yesterdayStart) groups[2].items.push(chat)
    else if (chat.updated_at >= weekStart) groups[3].items.push(chat)
    else groups[4].items.push(chat)
  }
  return groups.filter((group) => group.items.length > 0)
}

function formatChatTime(ts: number, lang: Language): string {
  const date = new Date(ts)
  const now = new Date()
  if (date.toDateString() === now.toDateString()) {
    return date.toLocaleTimeString(lang === 'pt' ? 'pt-BR' : 'en-US', { hour: '2-digit', minute: '2-digit' })
  }
  return date.toLocaleDateString(lang === 'pt' ? 'pt-BR' : 'en-US', { day: '2-digit', month: 'short' })
}

export default function Sidebar({
  open,
  onClose,
  chats,
  currentChatId,
  search,
  onSearch,
  onNewChat,
  onOpenChat,
  onRename,
  onDelete,
  onTogglePin,
  language,
  onLanguage,
  onOpenSettings,
  online,
  activeModel,
  streaming,
  t,
}: {
  open: boolean
  onClose: () => void
  chats: ChatSummary[]
  currentChatId: string | null
  search: string
  onSearch: (value: string) => void
  onNewChat: () => void
  onOpenChat: (id: string) => void
  onRename: (id: string, title: string) => void
  onDelete: (chat: ChatSummary) => void
  onTogglePin: (chat: ChatSummary) => void
  language: Language
  onLanguage: (language: Language) => void
  onOpenSettings: () => void
  online: boolean
  activeModel: ModelInfo | null
  streaming: boolean
  t: Translate
}) {
  const [renamingId, setRenamingId] = useState<string | null>(null)
  const [renameValue, setRenameValue] = useState('')
  const searchRef = useRef<HTMLInputElement>(null)
  const groups = useMemo(() => groupChats(chats, t), [chats, t])

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        searchRef.current?.focus()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  function beginRename(chat: ChatSummary) {
    setRenamingId(chat.id)
    setRenameValue(chat.title)
  }

  function commitRename(chat: ChatSummary) {
    const value = renameValue.trim()
    if (value && value !== chat.title) onRename(chat.id, value)
    setRenamingId(null)
    setRenameValue('')
  }

  return (
    <>
      {open && <div className="chat-sidebar-backdrop" onClick={onClose} aria-hidden="true" />}
      <aside className={`chat-sidebar ${open ? 'is-open' : ''}`} aria-label={t('appSection')}>
        <div className="chat-sidebar-top">
          <a className="chat-brand" href="/" title={t('backToSite')}>
            <img src="/dunas-icon.svg" width={28} height={28} alt="" />
            <span>{t('appName')}</span>
          </a>
          <button type="button" className="chat-icon-btn chat-sidebar-close" onClick={onClose} aria-label={t('closeMenu')}>
            <X size={17} />
          </button>
        </div>

        <button type="button" className="chat-new-btn" onClick={() => { onNewChat(); onClose() }}>
          <Plus size={16} />
          {t('newChat')}
        </button>

        <label className="chat-search">
          <Search size={14} />
          <input
            ref={searchRef}
            value={search}
            onChange={(event) => onSearch(event.target.value)}
            placeholder={t('searchChats')}
            aria-label={t('searchChats')}
          />
          {search && (
            <button type="button" onClick={() => onSearch('')} aria-label={t('close')}>
              <X size={13} />
            </button>
          )}
        </label>

        <div className="chat-list">
          {groups.length === 0 && (
            <div className="chat-list-empty">
              <strong>{search ? t('noResults') : t('noChats')}</strong>
              {!search && <p>{t('noChatsDesc')}</p>}
            </div>
          )}
          {groups.map((group) => (
            <div key={group.key} className="chat-group">
              <div className="chat-group-label">{group.label}</div>
              {group.items.map((chat) => {
                const active = chat.id === currentChatId
                const renaming = renamingId === chat.id
                return (
                  <div key={chat.id} className={`chat-list-item ${active ? 'is-active' : ''}`}>
                    {renaming ? (
                      <div className="chat-rename-row">
                        <input
                          value={renameValue}
                          onChange={(event) => setRenameValue(event.target.value)}
                          onKeyDown={(event) => {
                            if (event.key === 'Enter') commitRename(chat)
                            if (event.key === 'Escape') {
                              setRenamingId(null)
                              setRenameValue('')
                            }
                          }}
                          autoFocus
                          aria-label={t('renameChat')}
                        />
                        <button type="button" className="chat-icon-btn" onClick={() => commitRename(chat)} aria-label={t('saveTitle')}>
                          <Check size={13} />
                        </button>
                        <button type="button" className="chat-icon-btn" onClick={() => { setRenamingId(null); setRenameValue('') }} aria-label={t('cancel')}>
                          <X size={13} />
                        </button>
                      </div>
                    ) : (
                      <>
                        <button
                          type="button"
                          className="chat-list-main"
                          onClick={() => { onOpenChat(chat.id); onClose() }}
                          disabled={streaming && active}
                        >
                          <span className="chat-list-title">
                            {chat.pinned && <Pin size={10} />}
                            {chat.title || t('untitled')}
                          </span>
                          <span className="chat-list-meta">{formatChatTime(chat.updated_at, language)}</span>
                        </button>
                        <div className="chat-list-actions">
                          <button type="button" className="chat-icon-btn" onClick={() => onTogglePin(chat)} aria-label={chat.pinned ? t('unpin') : t('pin')} title={chat.pinned ? t('unpin') : t('pin')}>
                            <Pin size={12} />
                          </button>
                          <button type="button" className="chat-icon-btn" onClick={() => beginRename(chat)} aria-label={t('rename')} title={t('rename')}>
                            <Pencil size={12} />
                          </button>
                          <button type="button" className="chat-icon-btn chat-danger" onClick={() => onDelete(chat)} aria-label={t('delete')} title={t('delete')}>
                            <Trash size={12} />
                          </button>
                        </div>
                      </>
                    )}
                  </div>
                )
              })}
            </div>
          ))}
        </div>

        <div className="chat-sidebar-foot">
          <div className="chat-status-row">
            <span className={`chat-status-dot ${online ? 'is-online' : 'is-offline'}`} />
            <span className="chat-status-text">
              {online ? (activeModel ? activeModel.label : t('online')) : t('offline')}
            </span>
          </div>
          <div className="chat-sidebar-actions">
            <label className="chat-lang-select" title={t('language')}>
              <Globe size={13} />
              <select value={language} onChange={(event) => onLanguage(event.target.value as Language)} aria-label={t('language')}>
                <option value="pt">{t('portuguese')}</option>
                <option value="en">{t('english')}</option>
              </select>
            </label>
            <button type="button" className="chat-icon-btn" onClick={onOpenSettings} aria-label={t('settings')} title={t('settings')}>
              <Settings size={15} />
            </button>
          </div>
        </div>
      </aside>
    </>
  )
}
