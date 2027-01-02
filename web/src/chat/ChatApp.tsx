import { useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle,
  Download,
  Menu,
  Pencil,
  X,
  Check,
  LoaderCircle,
  WifiOff,
} from 'lucide-react'
import DuneCanvas from '../components/DuneCanvas'
import Sidebar from './Sidebar'
import ModelPicker from './ModelPicker'
import ThinkingPicker from './ThinkingPicker'
import ContextMonitor from './ContextMonitor'
import MessageList from './MessageList'
import Composer from './Composer'
import SettingsModal from './SettingsModal'
import { makeTranslator } from './i18n'
import {
  addMessage,
  clearChats,
  createChat,
  deleteChat,
  deleteMessage,
  getChat,
  getModels,
  getSettings,
  getStatus,
  infer,
  listChats,
  saveSettings,
  selectModel,
  updateChat,
  type InferenceResult,
} from './api'
import {
  defaultSettings,
  resolveThinkingMode,
  type AriaStatus,
  type ChatDetail,
  type ChatSummary,
  type Message,
  type MessageMeta,
  type ModelInfo,
  type Settings,
  type Usage,
} from './types'
import './Chat.css'

const STORAGE_KEY = 'the-dunas-chat-settings-v1'

function mergeSettings(raw: Partial<Settings> | null | undefined): Settings {
  const value = (raw && typeof raw === 'object' ? raw : {}) as Partial<Settings> & { thinking?: unknown }
  const thinking = typeof value.thinking === 'string'
    ? value.thinking
    : value.thinking === true
      ? 'on'
      : 'auto'
  return {
    ...defaultSettings,
    ...value,
    thinking,
    preserve_thinking: typeof value.preserve_thinking === 'boolean' ? value.preserve_thinking : null,
    language: value.language === 'en' ? 'en' : 'pt',
  }
}

function loadLocalSettings(): Partial<Settings> {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (!raw) return {}
    const parsed = JSON.parse(raw) as Partial<Settings>
    return parsed && typeof parsed === 'object' ? parsed : {}
  } catch {
    return {}
  }
}

function persistLocalSettings(settings: Settings) {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(settings))
  } catch {
    // ignore
  }
}

function estimateTokens(text: string): number {
  const trimmed = text.trim()
  if (!trimmed) return 0
  return Math.max(1, Math.ceil(trimmed.length / 4))
}

function titleFromText(text: string): string {
  const clean = text.replace(/\s+/g, ' ').trim()
  if (!clean) return 'New chat'
  return clean.length > 56 ? clean.slice(0, 56) + '…' : clean
}

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError'
}

function downloadText(filename: string, content: string, mime = 'text/plain;charset=utf-8') {
  const blob = new Blob([content], { type: mime })
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  document.body.appendChild(anchor)
  anchor.click()
  anchor.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function chatToMarkdown(chat: ChatDetail): string {
  const lines: string[] = ['# ' + chat.title, '']
  for (const message of chat.messages) {
    if (message.role === 'system') continue
    lines.push('## ' + (message.role === 'assistant' ? 'Aria' : 'You'))
    lines.push('')
    lines.push(message.content)
    lines.push('')
  }
  return lines.join('\n')
}

function buildCompletionPrompt(baseMessages: Message[], systemPrompt: string): string {
  const parts: string[] = []
  if (systemPrompt.trim()) parts.push(systemPrompt.trim())
  for (const message of baseMessages) {
    if ((message.role === 'user' || message.role === 'assistant') && message.content.trim()) {
      parts.push(message.content.trim())
    }
  }
  return parts.join('\n\n')
}

function buildChatMessages(baseMessages: Message[], systemPrompt: string) {
  const messages: Array<{ role: string; content: string; reasoning_content?: string }> = []
  if (systemPrompt.trim()) messages.push({ role: 'system', content: systemPrompt.trim() })
  for (const message of baseMessages) {
    if ((message.role === 'user' || message.role === 'assistant') && message.content.trim()) {
      const item: { role: string; content: string; reasoning_content?: string } = { role: message.role, content: message.content }
      if (message.role === 'assistant' && message.reasoning) item.reasoning_content = message.reasoning
      messages.push(item)
    }
  }
  return messages
}

export default function ChatApp() {
  const [settings, setSettings] = useState<Settings>(() => mergeSettings(loadLocalSettings()))
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [status, setStatus] = useState<AriaStatus | null>(null)
  const [models, setModels] = useState<ModelInfo[]>([])
  const [chats, setChats] = useState<ChatSummary[]>([])
  const [search, setSearch] = useState('')
  const [currentChatId, setCurrentChatId] = useState<string | null>(null)
  const [messages, setMessages] = useState<Message[]>([])
  const [loadingChat, setLoadingChat] = useState(false)
  const [composer, setComposer] = useState('')
  const [streaming, setStreaming] = useState(false)
  const [streamError, setStreamError] = useState<string | null>(null)
  const [lastUsage, setLastUsage] = useState<Usage | null>(null)
  const [switching, setSwitching] = useState(false)
  const [offline, setOffline] = useState(false)
  const [readyOnce, setReadyOnce] = useState(false)
  const [toast, setToast] = useState<{ message: string; kind: 'ok' | 'error' } | null>(null)
  const [confirmDelete, setConfirmDelete] = useState<ChatSummary | null>(null)
  const [confirmClear, setConfirmClear] = useState(false)
  const [headerRenaming, setHeaderRenaming] = useState(false)
  const [headerTitle, setHeaderTitle] = useState('')

  const abortRef = useRef<AbortController | null>(null)
  const requestSeqRef = useRef(0)
  const currentChatIdRef = useRef<string | null>(null)
  const lastStatusRef = useRef<string | null>(null)
  const toastTimerRef = useRef<number | null>(null)

  const t = useMemo(() => makeTranslator(settings.language), [settings.language])
  const activeModel = useMemo(() => {
    if (status?.active) return models.find((model) => model.id === status.active_model) ?? status.active
    return models.find((model) => model.id === status?.active_model) ?? null
  }, [models, status])
  const currentChat = useMemo(() => chats.find((chat) => chat.id === currentChatId) ?? null, [chats, currentChatId])
  const filteredChats = useMemo(() => {
    const query = search.trim().toLowerCase()
    if (!query) return chats
    return chats.filter((chat) => chat.title.toLowerCase().includes(query) || (chat.preview || '').toLowerCase().includes(query))
  }, [chats, search])

  const capacity = activeModel?.context_length ?? 8192
  const effectiveThinking = useMemo(
    () => resolveThinkingMode(settings.thinking, activeModel),
    [settings.thinking, activeModel],
  )
  const preserveThinking = settings.preserve_thinking ?? activeModel?.thinking?.preserve_default ?? false
  const includeReasoningInContext = Boolean(activeModel?.thinking?.preserve && preserveThinking)
  const conversationTokens = useMemo(() => {
    if (lastUsage) return lastUsage.total_tokens
    const parts = messages
      .filter((message) => message.role === 'user' || message.role === 'assistant')
      .map((message) => {
        if (includeReasoningInContext && message.role === 'assistant' && message.reasoning) {
          return message.content + '\n' + message.reasoning
        }
        return message.content
      })
    if (settings.system_prompt.trim()) parts.unshift(settings.system_prompt)
    return estimateTokens(parts.join('\n'))
  }, [lastUsage, messages, settings.system_prompt, includeReasoningInContext])
  const draftTokens = estimateTokens(composer)
  const monitorUsed = Math.min(capacity, conversationTokens + draftTokens)
  const contextPercent = capacity > 0 ? (monitorUsed / capacity) * 100 : 0
  const contextWarning = contextPercent >= settings.context_warn
  const contextFull = monitorUsed >= capacity
  const busy = switching || loadingChat
  const placeholder = activeModel && !activeModel.chat ? t('completionPlaceholder') : t('chatPlaceholder')

  function showToast(message: string, kind: 'ok' | 'error' = 'ok') {
    setToast({ message, kind })
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current)
    toastTimerRef.current = window.setTimeout(() => setToast(null), 3200)
  }

  async function refreshCollections() {
    try {
      const [modelData, chatData] = await Promise.all([getModels(), listChats()])
      setModels(modelData.models)
      setChats(chatData)
    } catch {
      // polling will retry
    }
  }

  useEffect(() => {
    let cancelled = false
    async function boot() {
      try {
        const [st, modelData, chatData, serverSettings] = await Promise.all([
          getStatus(),
          getModels(),
          listChats(),
          getSettings(),
        ])
        if (cancelled) return
        setStatus(st)
        setModels(modelData.models)
        setChats(chatData)
        setOffline(false)
        const merged = mergeSettings({ ...loadLocalSettings(), ...serverSettings })
        setSettings(merged)
        persistLocalSettings(merged)
        if (st.status === 'ready') setReadyOnce(true)
        lastStatusRef.current = st.status
      } catch {
        if (!cancelled) setOffline(true)
      }
    }
    boot()
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    const interval = window.setInterval(async () => {
      try {
        const st = await getStatus()
        if (cancelled) return
        setOffline(false)
        setStatus(st)
        if (st.status === 'ready') setReadyOnce(true)
        const previous = lastStatusRef.current
        lastStatusRef.current = st.status
        if (st.status === 'ready' && previous !== 'ready') {
          refreshCollections()
        }
      } catch {
        if (!cancelled) setOffline(true)
      }
    }, 1800)
    return () => {
      cancelled = true
      window.clearInterval(interval)
    }
  }, [])

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if ((event.ctrlKey || event.metaKey) && event.key === ',') {
        event.preventDefault()
        setSettingsOpen(true)
      }
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'n') {
        event.preventDefault()
        newChat()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  })

  useEffect(() => {
    return () => {
      if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current)
      abortRef.current?.abort()
    }
  }, [])

  useEffect(() => {
    currentChatIdRef.current = currentChatId
  }, [currentChatId])

  useEffect(() => {
    document.documentElement.lang = settings.language === 'pt' ? 'pt-BR' : 'en'
  }, [settings.language])

  function stopStream() {
    abortRef.current?.abort()
  }

  function newChat() {
    abortRef.current?.abort()
    requestSeqRef.current++
    currentChatIdRef.current = null
    setStreaming(false)
    setCurrentChatId(null)
    setMessages([])
    setComposer('')
    setLastUsage(null)
    setStreamError(null)
    setHeaderRenaming(false)
    setSidebarOpen(false)
  }

  async function openChat(id: string) {
    if (id === currentChatIdRef.current) {
      setSidebarOpen(false)
      return
    }
    abortRef.current?.abort()
    requestSeqRef.current++
    setStreaming(false)
    setSidebarOpen(false)
    setLoadingChat(true)
    setStreamError(null)
    try {
      const chat = await getChat(id)
      currentChatIdRef.current = chat.id
      setCurrentChatId(chat.id)
      setMessages(chat.messages)
      setComposer('')
      setHeaderRenaming(false)
      const lastAssistant = [...chat.messages].reverse().find((message) => message.role === 'assistant' && message.meta?.usage)
      setLastUsage(lastAssistant?.meta?.usage ?? null)
    } catch (error) {
      showToast(error instanceof Error ? error.message : t('errorChatLoad'), 'error')
    } finally {
      setLoadingChat(false)
    }
  }

  async function renameChat(id: string, title: string) {
    const clean = title.trim()
    if (!clean) return
    try {
      const updated = await updateChat(id, { title: clean })
      setChats((current) => current.map((chat) => (chat.id === id ? { ...chat, title: updated.title, updated_at: updated.updated_at } : chat)))
    } catch (error) {
      showToast(error instanceof Error ? error.message : t('errorChatSave'), 'error')
    }
  }

  async function togglePin(chat: ChatSummary) {
    try {
      const updated = await updateChat(chat.id, { pinned: !chat.pinned })
      setChats((current) => current.map((item) => (item.id === chat.id ? { ...item, pinned: updated.pinned, updated_at: updated.updated_at } : item)))
      setChats((current) => [...current].sort((a, b) => Number(b.pinned) - Number(a.pinned) || b.updated_at - a.updated_at))
    } catch (error) {
      showToast(error instanceof Error ? error.message : t('errorChatSave'), 'error')
    }
  }

  async function deleteChatConfirmed() {
    const chat = confirmDelete
    if (!chat) return
    try {
      await deleteChat(chat.id)
      setChats((current) => current.filter((item) => item.id !== chat.id))
      if (currentChatIdRef.current === chat.id) newChat()
      showToast(t('chatDeleted'))
    } catch (error) {
      showToast(error instanceof Error ? error.message : t('errorChatDelete'), 'error')
    } finally {
      setConfirmDelete(null)
    }
  }

  async function clearAllConfirmed() {
    try {
      await clearChats()
      setChats([])
      newChat()
      showToast(t('chatsCleared'))
    } catch (error) {
      showToast(error instanceof Error ? error.message : t('errorChatDelete'), 'error')
    } finally {
      setConfirmClear(false)
    }
  }

  async function exportAllChats() {
    try {
      const details: ChatDetail[] = []
      for (const chat of chats) {
        details.push(await getChat(chat.id))
      }
      downloadText('the-dunas-chats.json', JSON.stringify({ exported_at: new Date().toISOString(), chats: details }, null, 2), 'application/json')
      showToast(t('exportDone'))
    } catch (error) {
      showToast(error instanceof Error ? error.message : t('errorGeneric'), 'error')
    }
  }

  async function exportCurrentChat() {
    if (!currentChatId) return
    try {
      const chat = await getChat(currentChatId)
      const filename = (chat.title || 'chat').replace(/[^a-zA-Z0-9-_]+/g, '-').slice(0, 40) + '.md'
      downloadText(filename, chatToMarkdown(chat))
      showToast(t('exportDone'))
    } catch (error) {
      showToast(error instanceof Error ? error.message : t('errorGeneric'), 'error')
    }
  }

  async function handleSaveSettings(next: Settings) {
    const merged = mergeSettings(next)
    setSettings(merged)
    persistLocalSettings(merged)
    try {
      await saveSettings(merged)
      showToast(t('settingsSaved'))
    } catch {
      showToast(t('errorSettingsSave'), 'error')
    }
  }

  function handleThinking(mode: string) {
    const next = mergeSettings({ ...settings, thinking: mode })
    setSettings(next)
    persistLocalSettings(next)
    saveSettings({ thinking: mode }).catch(() => showToast(t('errorSettingsSave'), 'error'))
  }

  async function handleSelectModel(model: ModelInfo) {
    if (streaming) {
      showToast(t('switchModelBusy'), 'error')
      return
    }
    if (model.id === activeModel?.id) return
    setSwitching(true)
    setStreamError(null)
    try {
      const response = await selectModel(model.id)
      setStatus(response.status)
      setModels((current) => current.map((item) => (item.id === model.id ? { ...item, ...response.active } : item)))
      showToast(t('modelSwitched', { model: response.active.label }))
      refreshCollections()
    } catch (error) {
      showToast(error instanceof Error ? error.message : t('modelSwitchError'), 'error')
      try {
        setStatus(await getStatus())
      } catch {
        // ignore
      }
    } finally {
      setSwitching(false)
    }
  }

  async function runAssistant(chatId: string, model: ModelInfo, baseMessages: Message[], seq: number) {
    const tempId = 'local-assistant-' + seq
    const placeholder: Message = {
      id: tempId,
      role: 'assistant',
      content: '',
      reasoning: '',
      model_id: model.id,
      created_at: Date.now(),
      meta: {},
    }
    setMessages([...baseMessages, placeholder])
    setStreaming(true)
    setStreamError(null)
    setLastUsage(null)

    let content = ''
    let reasoning = ''
    let usage: Usage | undefined
    let timings: InferenceResult['timings']
    let finishReason: string | undefined
    const controller = new AbortController()
    abortRef.current = controller

    const updatePlaceholder = (patch: Partial<Message>) => {
      if (requestSeqRef.current !== seq) return
      setMessages((current) => current.map((message) => (message.id === tempId ? { ...message, ...patch } : message)))
    }

    const generation: Record<string, unknown> = {
      stream: settings.streaming,
      temperature: settings.temperature,
      min_p: settings.min_p,
      repetition_penalty: settings.repetition_penalty,
      repetition_window: settings.repetition_window,
    }
    if (settings.max_tokens > 0) generation.max_tokens = settings.max_tokens

    try {
      const chatPayload: Record<string, unknown> = {
        ...generation,
        messages: buildChatMessages(baseMessages, settings.system_prompt),
      }
      const thinkingCap = model.thinking
      if (thinkingCap?.supported) {
        const mode = resolveThinkingMode(settings.thinking, model)
        if (mode === 'off') {
          chatPayload.enable_thinking = false
        } else if (thinkingCap.efforts?.includes(mode)) {
          chatPayload.enable_thinking = true
          chatPayload.reasoning_effort = mode
        } else {
          chatPayload.enable_thinking = true
        }
        if (thinkingCap.preserve && settings.preserve_thinking !== null) chatPayload.preserve_thinking = settings.preserve_thinking
      }
      const result = await infer(
        model.chat ? '/api/infer/chat' : '/api/infer/completion',
        model.chat
          ? chatPayload
          : { ...generation, prompt: buildCompletionPrompt(baseMessages, settings.system_prompt) },
        {
          onDelta: (piece) => {
            content += piece
            updatePlaceholder({ content })
          },
          onReasoning: (piece) => {
            reasoning += piece
            updatePlaceholder({ reasoning })
          },
          onUsage: (value) => {
            usage = value
          },
          onTimings: (value) => {
            timings = value
          },
        },
        controller.signal,
      )
      if (requestSeqRef.current !== seq) return
      content = result.content || content
      reasoning = result.reasoning || reasoning
      usage = result.usage ?? usage
      timings = result.timings ?? timings
      finishReason = result.finishReason
      const meta: MessageMeta = {
        usage, timings, finish_reason: finishReason, model_id: model.id,
        thinking: model.thinking?.supported ? resolveThinkingMode(settings.thinking, model) : undefined,
      }
      let savedMessage: Message = { ...placeholder, content, reasoning: reasoning || null, meta }
      try {
        const saved = await addMessage(chatId, {
          role: 'assistant',
          content,
          reasoning: reasoning || undefined,
          model_id: model.id,
          meta,
        })
        savedMessage = saved.message
      } catch {
        showToast(t('errorChatSave'), 'error')
      }
      if (requestSeqRef.current !== seq) return
      setMessages((current) => current.map((message) => (message.id === tempId ? savedMessage : message)))
      setLastUsage(usage ?? null)
      refreshChats()
    } catch (error) {
      if (requestSeqRef.current !== seq) return
      if (isAbortError(error)) {
        if (content || reasoning) {
          const meta: MessageMeta = { aborted: true, model_id: model.id, usage, timings }
          let savedMessage: Message = { ...placeholder, content, reasoning: reasoning || null, meta }
          try {
            const saved = await addMessage(chatId, {
              role: 'assistant',
              content,
              reasoning: reasoning || undefined,
              model_id: model.id,
              meta,
            })
            savedMessage = saved.message
          } catch {
            // keep local message
          }
          if (requestSeqRef.current === seq) {
            setMessages((current) => current.map((message) => (message.id === tempId ? savedMessage : message)))
            refreshChats()
          }
        } else {
          setMessages((current) => current.filter((message) => message.id !== tempId))
        }
      } else {
        const message = error instanceof Error ? error.message : t('errorGeneric')
        setStreamError(message)
        if (content) {
          const meta: MessageMeta = { error: message, model_id: model.id, usage, timings }
          let savedMessage: Message = { ...placeholder, content, reasoning: reasoning || null, meta }
          try {
            const saved = await addMessage(chatId, {
              role: 'assistant',
              content,
              reasoning: reasoning || undefined,
              model_id: model.id,
              meta,
            })
            savedMessage = saved.message
          } catch {
            // keep local
          }
          if (requestSeqRef.current === seq) {
            setMessages((current) => current.map((item) => (item.id === tempId ? savedMessage : item)))
            refreshChats()
          }
        } else {
          setMessages((current) => current.filter((item) => item.id !== tempId))
        }
      }
    } finally {
      if (requestSeqRef.current === seq) {
        setStreaming(false)
        abortRef.current = null
      }
    }
  }

  async function refreshChats() {
    try {
      setChats(await listChats())
    } catch {
      // keep current list
    }
  }

  async function sendMessage(override?: string) {
    const text = (override ?? composer).trim()
    if (!text || streaming || !activeModel || status?.status !== 'ready' || offline) return
    const seq = ++requestSeqRef.current
    setStreamError(null)
    try {
      let chatId = currentChatIdRef.current
      if (!chatId) {
        const created = await createChat({
          title: titleFromText(text),
          model_id: activeModel.id,
          model_kind: activeModel.model_kind,
        })
        chatId = created.id
        currentChatIdRef.current = chatId
        setCurrentChatId(chatId)
        setChats((current) => [created, ...current])
      }
      let savedUser: Message
      try {
        const response = await addMessage(chatId, { role: 'user', content: text, model_id: activeModel.id, meta: {} })
        savedUser = response.message
      } catch (error) {
        showToast(error instanceof Error ? error.message : t('errorChatSave'), 'error')
        return
      }
      if (requestSeqRef.current !== seq) return
      const baseMessages: Message[] = [...messages, savedUser]
      setComposer('')
      await runAssistant(chatId, activeModel, baseMessages, seq)
    } catch (error) {
      if (requestSeqRef.current === seq) {
        showToast(error instanceof Error ? error.message : t('errorGeneric'), 'error')
      }
    }
  }

  async function regenerateLast() {
    if (streaming || !activeModel || !currentChatId || status?.status !== 'ready') return
    let lastAssistantIndex = -1
    for (let i = messages.length - 1; i >= 0; i--) {
      if (messages[i].role === 'assistant') {
        lastAssistantIndex = i
        break
      }
    }
    if (lastAssistantIndex < 0) return
    const lastAssistant = messages[lastAssistantIndex]
    const baseMessages = messages.slice(0, lastAssistantIndex)
    if (!baseMessages.some((message) => message.role === 'user')) return
    const seq = ++requestSeqRef.current
    if (lastAssistant.id) {
      try {
        await deleteMessage(currentChatId, lastAssistant.id)
      } catch {
        // continue even if already removed
      }
    }
    setLastUsage(null)
    setStreamError(null)
    await runAssistant(currentChatId, activeModel, baseMessages, seq)
  }

  function submitHeaderRename() {
    if (currentChatId) renameChat(currentChatId, headerTitle)
    setHeaderRenaming(false)
  }

  if (offline && !readyOnce) {
    return (
      <div className="chat-shell chat-fullscreen">
        <div className="chat-backdrop-art" aria-hidden="true"><DuneCanvas /></div>
        <div className="chat-state-card">
          <div className="chat-state-icon"><WifiOff size={24} /></div>
          <h1>{t('offlineTitle')}</h1>
          <p>{t('offlineDesc')}</p>
          <button type="button" className="button primary" onClick={() => window.location.reload()}>
            {t('retryConnection')}
          </button>
        </div>
      </div>
    )
  }

  if (!readyOnce && status && (status.status === 'loading' || status.status === 'starting')) {
    const loadingModel = models.find((model) => model.id === status.active_model) ?? status.active
    return (
      <div className="chat-shell chat-fullscreen">
        <div className="chat-backdrop-art" aria-hidden="true"><DuneCanvas /></div>
        <div className="chat-state-card">
          <div className="chat-state-icon"><LoaderCircle size={24} className="chat-spin" /></div>
          <h1>{t('loadingModel')}</h1>
          <p>{t('loadingModelDesc')}</p>
          {loadingModel && <span className="chat-state-model">{loadingModel.label}</span>}
        </div>
      </div>
    )
  }

  if (!readyOnce && status?.status === 'error') {
    return (
      <div className="chat-shell chat-fullscreen">
        <div className="chat-backdrop-art" aria-hidden="true"><DuneCanvas /></div>
        <div className="chat-state-card">
          <div className="chat-state-icon"><AlertTriangle size={24} /></div>
          <h1>{t('modelLoadError')}</h1>
          <p>{status.error || t('errorGeneric')}</p>
          <button type="button" className="button primary" onClick={() => window.location.reload()}>
            {t('retryModel')}
          </button>
        </div>
      </div>
    )
  }

  const composerNode = (
    <Composer
      value={composer}
      onChange={setComposer}
      onSend={() => sendMessage()}
      onStop={stopStream}
      streaming={streaming}
      disabled={offline || busy || status?.status !== 'ready' || !activeModel}
      ready={Boolean(activeModel) && status?.status === 'ready'}
      sendOnEnter={settings.sendOnEnter}
      placeholder={placeholder}
      activeModel={activeModel}
      contextWarning={contextWarning}
      contextFull={contextFull}
      contextPercent={contextPercent}
      t={t}
    />
  )

  return (
    <div className={`chat-shell ${settings.compact ? 'is-compact' : ''}`}>
      <Sidebar
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        chats={filteredChats}
        currentChatId={currentChatId}
        search={search}
        onSearch={setSearch}
        onNewChat={newChat}
        onOpenChat={openChat}
        onRename={renameChat}
        onDelete={(chat) => setConfirmDelete(chat)}
        onTogglePin={togglePin}
        language={settings.language}
        onOpenSettings={() => setSettingsOpen(true)}
        streaming={streaming}
        contextMonitor={(
          <ContextMonitor
            used={monitorUsed}
            capacity={capacity}
            percent={contextPercent}
            warn={contextWarning}
            promptTokens={lastUsage?.prompt_tokens ?? null}
            completionTokens={lastUsage?.completion_tokens ?? null}
            draftTokens={draftTokens}
            actual={Boolean(lastUsage)}
            contextWarn={settings.context_warn}
            t={t}
          />
        )}
        t={t}
      />

      <div className="chat-main">
        <div className="chat-header">
          <div className="chat-header-left">
            <button type="button" className="chat-icon-btn chat-menu-btn" onClick={() => setSidebarOpen(true)} aria-label={t('openMenu')}>
              <Menu size={19} />
            </button>
            <div className="chat-title-wrap">
              {headerRenaming ? (
                <div className="chat-header-rename">
                  <input
                    value={headerTitle}
                    onChange={(event) => setHeaderTitle(event.target.value)}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter') submitHeaderRename()
                      if (event.key === 'Escape') setHeaderRenaming(false)
                    }}
                    autoFocus
                    aria-label={t('renameChat')}
                  />
                  <button type="button" className="chat-icon-btn" onClick={submitHeaderRename} aria-label={t('saveTitle')}><Check size={15} /></button>
                  <button type="button" className="chat-icon-btn" onClick={() => setHeaderRenaming(false)} aria-label={t('cancel')}><X size={15} /></button>
                </div>
              ) : (
                <>
                  <h1 className="chat-title">{currentChat?.title || t('newChatTitle')}</h1>
                  {currentChat && (
                    <button
                      type="button"
                      className="chat-icon-btn chat-title-edit"
                      onClick={() => {
                        setHeaderTitle(currentChat.title)
                        setHeaderRenaming(true)
                      }}
                      aria-label={t('renameChat')}
                      title={t('renameChat')}
                    >
                      <Pencil size={13} />
                    </button>
                  )}
                </>
              )}
            </div>
          </div>
          <div className="chat-header-right">
            <ModelPicker
              models={models}
              activeModel={activeModel}
              switching={switching}
              busy={streaming}
              onSelect={handleSelectModel}
              t={t}
            />
            <ThinkingPicker
              model={activeModel}
              value={effectiveThinking}
              onChange={handleThinking}
              t={t}
            />
            {currentChat && messages.length > 0 && (
              <button type="button" className="chat-icon-btn chat-header-action" onClick={exportCurrentChat} title={t('export')} aria-label={t('export')}>
                <Download size={16} />
              </button>
            )}
          </div>
        </div>

        {offline && readyOnce && (
          <div className="chat-banner is-error">
            <WifiOff size={15} />
            {t('offlineDesc')}
          </div>
        )}

        {loadingChat ? (
          <>
            <div className="chat-loading-chat">
              <LoaderCircle size={20} className="chat-spin" />
              {t('loading')}
            </div>
            {composerNode}
          </>
        ) : messages.length === 0 ? (
          <div className="chat-empty">
            <div className="chat-empty-art" aria-hidden="true"><DuneCanvas /></div>
            <div className="chat-empty-stage">
              <div className="chat-empty-content">
                <h2>
                  {t('emptyTitle')} <em>{t('emptyTitleAccent')}</em>
                </h2>
              </div>
              {composerNode}
            </div>
          </div>
        ) : (
          <>
            <MessageList
              messages={messages}
              streaming={streaming}
              settings={settings}
              onRegenerate={regenerateLast}
              t={t}
            />
            {streamError && (
              <div className="chat-stream-error">
                <AlertTriangle size={15} />
                <span>{streamError}</span>
                <button type="button" className="chat-icon-btn" onClick={() => setStreamError(null)} aria-label={t('dismiss')}>
                  <X size={14} />
                </button>
              </div>
            )}
            {composerNode}
          </>
        )}
      </div>

      {switching && (
        <div className="chat-model-overlay">
          <LoaderCircle size={22} className="chat-spin" />
          <strong>{t('loadingModel')}</strong>
          <span>{t('loadingModelDesc')}</span>
        </div>
      )}

      {settingsOpen && (
        <SettingsModal
          settings={settings}
          onClose={() => setSettingsOpen(false)}
          onSave={handleSaveSettings}
          onClearAll={() => {
            setSettingsOpen(false)
            setConfirmClear(true)
          }}
          onExportAll={exportAllChats}
          activeModel={activeModel}
          status={status ?? { status: 'starting', active_model: null, error: null, active: null, models_count: models.length, aria_url: '' }}
          modelCount={models.length}
        />
      )}

      {confirmDelete && (
        <div className="chat-modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) setConfirmDelete(null) }}>
          <div className="chat-modal chat-confirm" role="alertdialog" aria-modal="true" aria-label={t('deleteChatTitle')}>
            <div className="chat-confirm-icon"><AlertTriangle size={20} /></div>
            <h2>{t('deleteChatTitle')}</h2>
            <p>{t('deleteChatDesc')}</p>
            <div className="chat-confirm-chat">“{confirmDelete.title}”</div>
            <div className="chat-modal-foot">
              <button type="button" className="button compact" onClick={() => setConfirmDelete(null)}>{t('cancel')}</button>
              <button type="button" className="button compact chat-danger-btn" onClick={deleteChatConfirmed}>{t('confirmDelete')}</button>
            </div>
          </div>
        </div>
      )}

      {confirmClear && (
        <div className="chat-modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) setConfirmClear(false) }}>
          <div className="chat-modal chat-confirm" role="alertdialog" aria-modal="true" aria-label={t('clearAllTitle')}>
            <div className="chat-confirm-icon"><AlertTriangle size={20} /></div>
            <h2>{t('clearAllTitle')}</h2>
            <p>{t('clearAllDesc')}</p>
            <div className="chat-modal-foot">
              <button type="button" className="button compact" onClick={() => setConfirmClear(false)}>{t('cancel')}</button>
              <button type="button" className="button compact chat-danger-btn" onClick={clearAllConfirmed}>{t('confirmClear')}</button>
            </div>
          </div>
        </div>
      )}

      {toast && (
        <div className={`chat-toast ${toast.kind === 'error' ? 'is-error' : ''}`} role="status">
          {toast.kind === 'error' ? <AlertTriangle size={15} /> : <Check size={15} />}
          {toast.message}
        </div>
      )}
    </div>
  )
}
