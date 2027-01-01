import type {
  AriaStatus,
  ChatDetail,
  ChatSummary,
  Message,
  MessageMeta,
  ModelInfo,
  Settings,
  Timings,
  Usage,
} from './types'

export class ApiError extends Error {
  status: number
  constructor(message: string, status = 0) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function parseError(response: Response): Promise<ApiError> {
  let message = 'Request failed (' + response.status + ')'
  try {
    const data = (await response.json()) as { error?: { message?: string } | string; message?: string }
    if (data && typeof data === 'object') {
      if (typeof data.error === 'string') message = data.error
      else if (data.error && typeof data.error.message === 'string') message = data.error.message
      else if (typeof data.message === 'string') message = data.message
    }
  } catch {
    try {
      const text = await response.text()
      if (text) message = text.slice(0, 300)
    } catch {
      // ignore
    }
  }
  return new ApiError(message, response.status)
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, init)
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error
    throw new ApiError('Network error: could not reach the chat server.', 0)
  }
  if (!response.ok) throw await parseError(response)
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

const jsonHeaders = { 'Content-Type': 'application/json' }

export function getStatus(): Promise<AriaStatus> {
  return request<AriaStatus>('/api/status')
}

export async function getModels(): Promise<{ models: ModelInfo[]; active: string | null; status: AriaStatus }> {
  return request('/api/models')
}

export async function selectModel(id: string): Promise<{ status: AriaStatus; active: ModelInfo }> {
  return request('/api/models/select', {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify({ id }),
  })
}

export async function listChats(query = ''): Promise<ChatSummary[]> {
  const suffix = query ? '?q=' + encodeURIComponent(query) : ''
  const data = await request<{ chats: ChatSummary[] }>('/api/chats' + suffix)
  return data.chats
}

export function getChat(id: string): Promise<ChatDetail> {
  return request<ChatDetail>('/api/chats/' + encodeURIComponent(id))
}

export function createChat(payload: { title?: string; model_id?: string | null; model_kind?: string | null }): Promise<ChatDetail> {
  return request<ChatDetail>('/api/chats', {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify(payload),
  })
}

export function updateChat(
  id: string,
  patch: { title?: string; pinned?: boolean; model_id?: string | null; model_kind?: string | null },
): Promise<ChatDetail> {
  return request<ChatDetail>('/api/chats/' + encodeURIComponent(id), {
    method: 'PATCH',
    headers: jsonHeaders,
    body: JSON.stringify(patch),
  })
}

export function deleteChat(id: string): Promise<{ ok: boolean }> {
  return request('/api/chats/' + encodeURIComponent(id), { method: 'DELETE' })
}

export function clearChats(): Promise<{ ok: boolean }> {
  return request('/api/chats', { method: 'DELETE' })
}

export async function addMessage(
  chatId: string,
  payload: { role: string; content: string; reasoning?: string | null; model_id?: string | null; meta?: MessageMeta },
): Promise<{ message: Message; chat: ChatDetail }> {
  return request('/api/chats/' + encodeURIComponent(chatId) + '/messages', {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify(payload),
  })
}

export function deleteMessage(chatId: string, messageId: string): Promise<{ ok: boolean }> {
  return request('/api/chats/' + encodeURIComponent(chatId) + '/messages/' + encodeURIComponent(messageId), {
    method: 'DELETE',
  })
}

export async function getSettings(): Promise<Partial<Settings>> {
  const data = await request<{ settings: Partial<Settings> }>('/api/settings')
  return data.settings || {}
}

export async function saveSettings(settings: Partial<Settings>): Promise<Partial<Settings>> {
  const data = await request<{ settings: Partial<Settings> }>('/api/settings', {
    method: 'PUT',
    headers: jsonHeaders,
    body: JSON.stringify(settings),
  })
  return data.settings || {}
}

export type StreamHandlers = {
  onDelta?: (text: string) => void
  onReasoning?: (text: string) => void
  onUsage?: (usage: Usage) => void
  onTimings?: (timings: Timings) => void
}

export type InferenceResult = {
  content: string
  reasoning: string
  usage?: Usage
  timings?: Timings
  finishReason?: string
}

type ChatChunk = {
  choices?: Array<{
    delta?: { content?: string | null; reasoning_content?: string | null; reasoning?: string | null }
    text?: string | null
    message?: { content?: string | null; reasoning_content?: string | null; reasoning?: string | null }
    finish_reason?: string | null
  }>
  usage?: Usage | null
  timings?: Timings | null
}

function parseTimings(data: ChatChunk): Timings | undefined {
  if (!data.timings) return undefined
  return {
    first_token_ms: data.timings.first_token_ms,
    prompt_tps: data.timings.prompt_tps,
    decode_tps: data.timings.decode_tps,
  }
}

export async function infer(
  endpoint: '/api/infer/chat' | '/api/infer/completion',
  payload: Record<string, unknown>,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<InferenceResult> {
  let response: Response
  try {
    response = await fetch(endpoint, {
      method: 'POST',
      headers: jsonHeaders,
      body: JSON.stringify(payload),
      signal,
    })
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error
    throw new ApiError('Network error: could not reach the chat server.', 0)
  }
  if (!response.ok) throw await parseError(response)

  const contentType = response.headers.get('content-type') || ''
  const result: InferenceResult = { content: '', reasoning: '' }

  if (contentType.includes('text/event-stream') && response.body) {
    const reader = response.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    try {
      while (true) {
        const { value, done } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        let newlineIndex = buffer.indexOf('\n')
        while (newlineIndex >= 0) {
          const line = buffer.slice(0, newlineIndex).replace(/\r$/, '')
          buffer = buffer.slice(newlineIndex + 1)
          newlineIndex = buffer.indexOf('\n')
          if (!line.startsWith('data:')) continue
          const raw = line.slice(5).trim()
          if (!raw) continue
          if (raw === '[DONE]') continue
          let data: ChatChunk
          try {
            data = JSON.parse(raw) as ChatChunk
          } catch {
            continue
          }
          const choice = data.choices?.[0]
          const delta = choice?.delta
          const contentPiece = delta?.content ?? choice?.text ?? ''
          const reasoningPiece = delta?.reasoning_content ?? delta?.reasoning ?? ''
          if (contentPiece) {
            result.content += contentPiece
            handlers.onDelta?.(contentPiece)
          }
          if (reasoningPiece) {
            result.reasoning += reasoningPiece
            handlers.onReasoning?.(reasoningPiece)
          }
          if (data.usage) {
            result.usage = {
              prompt_tokens: data.usage.prompt_tokens ?? 0,
              completion_tokens: data.usage.completion_tokens ?? 0,
              total_tokens: data.usage.total_tokens ?? 0,
            }
            handlers.onUsage?.(result.usage)
          }
          const timings = parseTimings(data)
          if (timings) {
            result.timings = timings
            handlers.onTimings?.(timings)
          }
          if (choice?.finish_reason) result.finishReason = choice.finish_reason
        }
      }
    } finally {
      reader.releaseLock()
    }
    return result
  }

  // Non-streaming JSON response (also handles a server that ignored stream:true)
  const data = (await response.json()) as ChatChunk
  const choice = data.choices?.[0]
  const message = choice?.message
  const content = message?.content ?? choice?.text ?? ''
  const reasoning = message?.reasoning_content ?? message?.reasoning ?? ''
  result.content = content
  result.reasoning = reasoning
  if (content) handlers.onDelta?.(content)
  if (reasoning) handlers.onReasoning?.(reasoning)
  if (data.usage) {
    result.usage = {
      prompt_tokens: data.usage.prompt_tokens ?? 0,
      completion_tokens: data.usage.completion_tokens ?? 0,
      total_tokens: data.usage.total_tokens ?? 0,
    }
    handlers.onUsage?.(result.usage)
  }
  const timings = parseTimings(data)
  if (timings) {
    result.timings = timings
    handlers.onTimings?.(timings)
  }
  if (choice?.finish_reason) result.finishReason = choice.finish_reason
  return result
}
