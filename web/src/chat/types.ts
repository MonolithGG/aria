export type Language = 'pt' | 'en'

export type Usage = {
  prompt_tokens: number
  completion_tokens: number
  total_tokens: number
}

export type Timings = {
  first_token_ms?: number
  prompt_tps?: number
  decode_tps?: number
}

export type ModelInfo = {
  id: string
  filename: string
  family: string
  family_label: string
  model: string
  model_label: string
  label: string
  mode: string
  context_length: number
  chat: boolean
  model_kind: 'chat' | 'completion'
  capabilities: string[]
  size_bytes: number
  size_mb: number
}

export type AriaStatus = {
  status: 'starting' | 'loading' | 'ready' | 'error' | 'stopped'
  active_model: string | null
  error: string | null
  active: ModelInfo | null
  models_count: number
  aria_url: string
}

export type MessageMeta = {
  usage?: Usage
  timings?: Timings
  finish_reason?: string
  model_id?: string
  aborted?: boolean
  error?: string
}

export type Message = {
  id?: string
  chat_id?: string
  role: 'user' | 'assistant' | 'system'
  content: string
  reasoning?: string | null
  model_id?: string | null
  created_at?: number
  meta?: MessageMeta
}

export type ChatSummary = {
  id: string
  title: string
  model_id: string | null
  model_kind: string | null
  pinned: boolean
  created_at: number
  updated_at: number
  message_count: number
  preview: string
}

export type ChatDetail = ChatSummary & {
  messages: Message[]
}

export type Settings = {
  language: Language
  sendOnEnter: boolean
  streaming: boolean
  showTimings: boolean
  showReasoning: boolean
  compact: boolean
  temperature: number
  min_p: number
  repetition_penalty: number
  repetition_window: number
  max_tokens: number
  system_prompt: string
  thinking: boolean
  context_warn: number
}

export const defaultSettings: Settings = {
  language: 'pt',
  sendOnEnter: true,
  streaming: true,
  showTimings: true,
  showReasoning: true,
  compact: false,
  temperature: 0.7,
  min_p: 0.05,
  repetition_penalty: 1.15,
  repetition_window: 64,
  max_tokens: 512,
  system_prompt: '',
  thinking: false,
  context_warn: 80,
}
