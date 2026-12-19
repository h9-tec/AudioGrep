export interface Job {
  id: string
  status: 'running' | 'cancelled' | 'done' | 'failed'
  current: string
  folder_id: number
  revision: number
  priority_file_id?: number | null
  voice_scan?: boolean
  completed: number
  total: number
  error: string | null
}

export interface Recording {
  id: number
  name: string
  path: string
  folder_id: number
  duration: number
  searched_seconds: number
  captions: boolean
  video: boolean
  status: 'ready' | 'pending' | 'indexing' | 'error' | 'missing'
  error: string | null
}

export type Folder = { id: number; path: string; demo?: boolean }
export type Library = {
  folders: Folder[]
  files: Recording[]
  job: Job | null
  model_ready: boolean
  cascade?: boolean
  device: string
}
export interface Match {
  file_id: number
  file: string
  start: number
  end: number
  score: number
  text: string
  matched_by: string[]
}
export interface Selection {
  file: Recording
  start: number
  end: number
  playOnOpen: boolean
  isMatch: boolean
}

export type ClipFormat = 'wav' | 'mp3' | 'mp4'
export type Query = string | File
export type InitialSearch = { results: Match[]; live_id?: string }
export type SpokenProgress = { scanned_files: number; total_files: number; current?: string | null }
export type LiveSearch = { results: Match[]; done: boolean; error?: string | null } & Partial<SpokenProgress>

async function request(path: string, options?: RequestInit): Promise<Response> {
  const res = await fetch('/api' + path, options)
  if (!res.ok) {
    const data = await res.json().catch(() => ({}))
    const detail = Array.isArray(data.detail)
      ? data.detail.map((item: { msg: string }) => item.msg).join('. ')
      : data.detail
    throw new Error(detail || 'The request failed (' + res.status + '). Try again.')
  }
  return res
}

export async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await request(path, options)
  return res.status === 204 ? undefined as T : await res.json()
}

export function json(body: unknown): RequestInit {
  return { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
}

export async function search(query: Query, filter: { folder_id?: number; file_id?: number }, signal: AbortSignal, broad = false, cascade?: boolean) {
  let url: string
  let options: RequestInit
  if (typeof query === 'string') {
    url = '/search/text'
    options = json({ query, limit: 100, broad, ...filter })
  } else {
    const body = new FormData()
    body.append('audio', query)
    body.append('limit', '100')
    if (cascade !== undefined) body.append('cascade', String(cascade))
    if (broad) body.append('broad', 'true')
    for (const [k, v] of Object.entries(filter)) if (v !== undefined) body.append(k, String(v))
    url = '/search/audio'
    options = { method: 'POST', body }
  }
  return api<InitialSearch>(url, { ...options, signal })
}

export async function spokenExample(signal: AbortSignal) {
  const response = await request('/examples/casa-branca', { signal })
  return new File([await response.blob()], 'Casa Branca.flac', { type: 'audio/flac' })
}

export async function exportClip(file: Recording, start: number, end: number, format: ClipFormat) {
  const res = await request('/clips/export', json({ file_id: file.id, start, end, format }))
  const url = URL.createObjectURL(await res.blob())
  const a = document.createElement('a')
  const disposition = res.headers.get('Content-Disposition') || ''
  const unicodeName = disposition.match(/filename\*=utf-8''([^;]+)/i)?.[1]
  const name = unicodeName ? decodeURIComponent(unicodeName) : disposition.match(/filename="([^"]+)"/)?.[1]
  a.href = url
  a.download = name || file.name.replace(/\.[^.]+$/, '') + '-clip.' + format
  a.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 60_000)
}
