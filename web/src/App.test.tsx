// @vitest-environment jsdom
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import App from './App'
import { clock, normalize, parseClock } from './helpers'

const folder = { id: 12, path: '/media/interviews' }
const file = { id: 20, folder_id: 12, name: 'رمضان.wav', path: '/media/interviews/رمضان.wav',
  duration: 4, status: 'ready', video: false, error: null }
const response = { file_id: 20, file: file.name, start: 1.13, end: 2.33, text: 'مع إِسلام', matched_by: ['transcript'] }
const job = { id: 'active', folder_id: folder.id, status: 'running', completed: 0, total: 1,
  current: file.name, revision: 1, error: null }
const scanning = { folders: [folder], job, model_ready: true, device: 'cpu',
  files: [{ ...file, status: 'indexing', searched_seconds: 3, captions: true }] }

let root: Root
let node: HTMLDivElement
const send = vi.fn()
beforeEach(() => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  vi.stubGlobal('fetch', send)
  send.mockReset()
  node = document.createElement('div')
  document.body.append(node)
  root = createRoot(node)
})

afterEach(() => {
  act(() => root.unmount())
  node.remove()
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

async function open(empty = false) {
  send.mockResolvedValueOnce(Response.json({
    folders: empty ? [] : [folder], files: empty ? [] : [file], job: null, model_ready: false, device: 'cpu',
  }))
  await act(async () => root.render(<App />))
}

function button(label: string) {
  const el = Array.from(node.querySelectorAll('button')).find(n => n.textContent?.includes(label))
  if (!el) throw Error('Button missing ' + label)
  return el
}

function fill(text: string, selector = 'input[type=search]') {
  const field = node.querySelector<HTMLInputElement>(selector)!
  act(() => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(field, text)
    field.dispatchEvent(new Event('input', { bubbles: true }))
  })
}

async function advance(ms: number) {
  await act(async () => { await vi.advanceTimersByTimeAsync(ms) })
}

test('welcome submits a scoped live search and later hits preserve preview and clip edits', async () => {
  vi.useFakeTimers()
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {})
  const play = vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined)
  await open(true)
  fill('اسلام')
  let polls = 0
  send.mockImplementation(async (url: string, init?: RequestInit) => {
    if (url === '/api/library/import' || url === '/api/jobs/active') return Response.json(job)
    if (url === '/api/search/text') return Response.json({ results: [], live_id: 'watch' })
    if (url === '/api/library') return Response.json(polls < 2 ? scanning :
      { ...scanning, files: [file], job: { ...job, status: 'done', completed: 1 } })
    if (url === '/api/waveform/20') return new Promise(() => {})
    if (url === '/api/search/live/watch') {
      if (init?.method === 'DELETE') return new Response(null, { status: 204 })
      const hit = { ...response, matched_by: ['captions'] }
      return Response.json(++polls === 1 ? { results: [hit], done: false } :
        { results: [{ ...hit, start: 3.4, end: 3.8 }, hit], done: true })
    }
    throw Error('Unexpected URL ' + url)
  })
  await act(async () => button('Choose folder to search').click())
  expect(JSON.parse(send.mock.calls.find(([url]) => url === '/api/search/text')![1].body))
    .toEqual({ query: 'اسلام', limit: 100, folder_id: 12, broad: false })
  expect(node.querySelector<HTMLInputElement>('input[type=search]')?.disabled).toBe(false)
  expect(node.textContent).toContain('Live results')
  expect(node.textContent).not.toContain('No matches')
  expect(node.textContent).toContain('3s searchable')
  await advance(50)
  expect(node.querySelector('.evidence')?.textContent).toBe('captions')
  await act(async () => button(response.text).click())
  const video = node.querySelector('video')
  const input = node.querySelector<HTMLInputElement>('input[aria-label="In time"]')!
  input.value = '00:01.500'
  act(() => { input.dispatchEvent(new Event('focusout', { bubbles: true })) })
  await advance(700)
  expect(node.textContent).toContain('2 matches')
  expect(node.querySelector('.coverage')).toBeNull()
  expect(node.querySelector('video')).toBe(video)
  expect(play).toHaveBeenCalledTimes(1)
  expect(input.value).toBe('00:01.500')
  expect(send.mock.calls.some(([url, opts]) => url === '/api/search/live/watch' && opts.method === 'DELETE')).toBe(true)
  expect(send.mock.calls.filter(([url]) => url === '/api/library')).toHaveLength(3)
})

test('pending file filter prioritizes the recording and ignores stale live updates', async () => {
  vi.useFakeTimers()
  const snapshot = { ...scanning, files: [{ ...file, status: 'pending', duration: 0, searched_seconds: 0 }] }
  let searches = 0
  let complete!: (r: Response) => void
  send.mockImplementation(async (url: string, init?: RequestInit) => {
    if (url === '/api/library') return Response.json(snapshot)
    if (url === '/api/search/text') return Response.json({ results: [], live_id: String(++searches) })
    if (url === '/api/jobs/active/priority') return Response.json({ ...job, priority_file_id: file.id })
    if (init?.method === 'DELETE') return new Response(null, { status: 204 })
    if (url === '/api/search/live/1') return new Promise<Response>(resolve => { complete = resolve })
    throw Error('Unexpected URL ' + url)
  })
  await act(async () => root.render(<App />))
  fill('spoken word')
  await act(async () => node.querySelector('form')!.requestSubmit())
  await advance(700)
  await act(async () => button('Include similar spellings').click())
  const filter = node.querySelector<HTMLSelectElement>('.filter')!
  await act(async () => {
    filter.value = String(file.id)
    filter.dispatchEvent(new Event('change', { bubbles: true }))
  })
  expect(JSON.parse(send.mock.calls.find(([url]) => url === '/api/jobs/active/priority')![1].body))
    .toEqual({ file_id: file.id })
  expect(JSON.parse(send.mock.calls.filter(([url]) => url === '/api/search/text').at(-1)![1].body))
    .toEqual({ query: 'spoken word', file_id: file.id, broad: true, limit: 100 })
  await act(async () => complete(Response.json({ results: [response], done: true })))
  expect(node.textContent).not.toContain('Preparing preview')
  expect(node.textContent).toContain('Listening for matches')
  act(() => { document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })) })
  expect(send.mock.calls.filter(([, init]) => init?.method === 'DELETE').map(([url]) => url))
    .toEqual(['/api/search/live/1', '/api/search/live/2', '/api/search/live/3'])
})

test('folder path dialog pre-fills the search and partial cancellation does not report a final miss', async () => {
  HTMLDialogElement.prototype.showModal = function () { this.open = true }
  HTMLDialogElement.prototype.close = function () { this.open = false }
  await open(true)
  fill('workshop')
  act(() => button('Enter folder path').click())
  expect(node.querySelector<HTMLInputElement>('dialog input[type=search]')?.value).toBe('workshop')
  fill('interview', 'dialog input[type=search]')
  fill(folder.path, 'dialog [data-initial-focus]')
  send.mockResolvedValueOnce(Response.json(job))
    .mockResolvedValueOnce(Response.json({ results: [] }))
    .mockResolvedValueOnce(Response.json({ ...scanning, job: { ...job, status: 'cancelled' } }))
  await act(async () => button('Search folder').click())
  expect(JSON.parse(send.mock.calls[1][1].body)).toEqual({ path: folder.path })
  expect(JSON.parse(send.mock.calls[2][1].body)).toMatchObject({ query: 'interview', folder_id: 12 })
  expect(node.textContent).toContain('No matches in the part searched')
  expect(node.textContent).not.toContain('No matches found')
})

test('spoken search can finish before import and receives metadata for hits in the queue', async () => {
  vi.useFakeTimers()
  const spokenHit = { ...response, text: '', matched_by: ['acoustic'] }
  let polls = 0
  send.mockImplementation(async (url: string, init?: RequestInit) => {
    if (url === '/api/library') return Response.json(polls > 0 ? scanning :
      { ...scanning, files: [{ ...file, duration: 0, status: 'pending' }] })
    if (url === '/api/search/audio') return Response.json({ results: [], live_id: 'voice' })
    if (url === '/api/jobs/active') return Response.json({ ...job, voice_scan: true })
    if (url === '/api/search/live/voice') {
      if (init?.method === 'DELETE') return new Response(null, { status: 204 })
      return Response.json({ results: [spokenHit], total_files: 1, scanned_files: polls++,
        done: polls === 2, current: file.name })
    }
    throw Error('Unexpected URL ' + url)
  })
  await act(async () => root.render(<App />))
  act(() => node.querySelector<HTMLInputElement>('.early-exit input')!.click())
  const picker = node.querySelector('input[type=file]')!
  Object.defineProperty(picker, 'files', { value: [new File(['test'], 'spoken.wav')] })
  await act(async () => { picker.dispatchEvent(new Event('change', { bubbles: true })) })
  expect(send.mock.calls.find(([url]) => url === '/api/search/audio')![1].body.get('cascade')).toBe('true')
  await advance(50)
  expect(button('Matched by sound').disabled).toBe(false)
  expect(node.querySelector('.coverage')?.textContent).toContain('0 / 1 files searched · ' + file.name)
  await advance(700)
  expect(button('Matched by sound').disabled).toBe(false)
  expect(node.textContent).toContain('Spoken search complete · 1 file searched')
  expect(node.textContent).not.toContain('Live results')
  expect(button('Cancel import').disabled).toBe(false)
})

test('long queues render in batches and the filter reaches every recording', async () => {
  const files = Array.from({ length: 300 }, (_, id) => ({ ...file, id: id + 1, status: 'pending' }))
  send.mockResolvedValueOnce(Response.json({ ...scanning, files }))
  await act(async () => root.render(<App />))
  expect(node.querySelectorAll('.row')).toHaveLength(100)
  expect(node.querySelectorAll('.filter option')).toHaveLength(301)
  act(() => button('Show more recordings').click())
  expect(node.querySelectorAll('.row')).toHaveLength(200)
})

test('live poll failure keeps partial results and disconnects on unmount after retry', async () => {
  vi.useFakeTimers()
  send.mockResolvedValueOnce(Response.json(scanning))
    .mockResolvedValueOnce(Response.json({ results: [response], live_id: 'first' }))
    .mockResolvedValueOnce(Response.json({ detail: 'Connection lost' }, { status: 500 }))
    .mockResolvedValueOnce(new Response(null, { status: 204 }))
    .mockResolvedValueOnce(Response.json({ results: [], live_id: 'retry' }))
    .mockResolvedValueOnce(new Response(null, { status: 204 }))
  await act(async () => root.render(<App />))
  fill('اسلام')
  await act(async () => node.querySelector('form')!.requestSubmit())
  await advance(700)
  expect(node.textContent).toContain('Search interrupted')
  expect(node.querySelector('[role=alert]')?.textContent).toBe('Connection lost')
  expect(button(response.text)).toBeTruthy()
  await act(async () => node.querySelector('form')!.requestSubmit())
  expect(node.textContent).toContain('Live results')
  act(() => root.render(null))
  expect(send.mock.calls.filter(([, init]) => init?.method === 'DELETE').map(([url]) => url))
    .toEqual(['/api/search/live/first', '/api/search/live/retry'])
})

test('empty library offers local import and handles a cancelled native dialog', async () => {
  await open(true)
  expect(node.textContent).toContain('downloads the speech model')
  expect(node.textContent).not.toContain('Include similar spellings')
  send.mockResolvedValueOnce(new Response(null, { status: 204 }))
  await act(async () => button('Choose folder').click())
  expect(send.mock.lastCall?.[0]).toEqual('/api/library/import')
  expect(button('Choose folder').disabled).toBe(false)
  expect(node.querySelector('[role=alert]')).toBeNull()
})

test('text highlights Arabic without stripping displayed diacritics and clears stale filters', async () => {
  await open()
  send.mockImplementation(() => Promise.resolve(Response.json({ results: [response] })))
  const field = node.querySelector('input[type=search]') as HTMLInputElement
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!
  act(() => {
    setter.call(field, 'اسلام')
    field.dispatchEvent(new Event('input', { bubbles: true }))
  })
  await act(async () => node.querySelector('form')!.requestSubmit())
  expect(node.querySelector('mark')?.textContent).toBe('إِسلام')
  expect(node.textContent).toContain('00:01.130')
  await act(async () => button('interviews').click())
  expect(JSON.parse(send.mock.lastCall?.[1].body).folder_id).toBe(12)
  await act(async () => button('All recordings').click())
  expect(JSON.parse(send.mock.lastCall?.[1].body)).toEqual({ query: 'اسلام', limit: 100, broad: false })
  expect(button('Include similar spellings')).toBeTruthy()
})

test('typed searches start exact and can include similar spellings on zero results', async () => {
  await open()
  send.mockImplementation(() => Promise.resolve(Response.json({ results: [] })))
  const field = node.querySelector('input[type=search]') as HTMLInputElement
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!
  act(() => {
    setter.call(field, 'Kubernetess')
    field.dispatchEvent(new Event('input', { bubbles: true }))
  })
  await act(async () => node.querySelector('form')!.requestSubmit())
  expect(JSON.parse(send.mock.lastCall?.[1].body).broad).toBe(false)
  expect(node.textContent).toContain('No matches found')
  await act(async () => button('Include similar spellings').click())
  expect(send.mock.lastCall?.[0]).toBe('/api/search/text')
  expect(JSON.parse(send.mock.lastCall?.[1].body)).toEqual({ query: 'Kubernetess', limit: 100, broad: true })
  await act(async () => button('interviews').click())
  expect(JSON.parse(send.mock.lastCall?.[1].body)).toMatchObject({ folder_id: 12, broad: true })
  await act(async () => button('Show exact spelling only').click())
  expect(JSON.parse(send.mock.lastCall?.[1].body)).toMatchObject({ folder_id: 12, broad: false })
})

test('uploaded query stays available when weaker acoustic retrieval is requested', async () => {
  await open()
  const clip = new File(['bytes'], 'spoken.wav')
  send.mockImplementation(() => Promise.resolve(Response.json({ results: [] })))
  const picker = node.querySelector('input[type=file]')!
  Object.defineProperty(picker, 'files', { value: [clip] })
  await act(async () => { picker.dispatchEvent(new Event('change', { bubbles: true })) })
  expect(send.mock.lastCall?.[0]).toBe('/api/search/audio')
  expect(send.mock.lastCall?.[1].body.get('broad')).toBeNull()
  await act(async () => button('Include weaker matches').click())
  expect(send.mock.lastCall?.[1].body.get('broad')).toBe('true')
  expect(send.mock.lastCall?.[1].body.get('audio').name).toBe('spoken.wav')
})

test('escape cancels a slow response and keeps the cleared library visible', async () => {
  await open()
  let complete!: (r: Response) => void
  send.mockImplementation(() => new Promise<Response>(resolve => { complete = resolve }))
  const picker = node.querySelector('input[type=file]')!
  Object.defineProperty(picker, 'files', { value: [new File(['test'], 'sample.wav')] })
  act(() => { picker.dispatchEvent(new Event('change', { bubbles: true })) })
  act(() => { document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })) })
  expect(send.mock.lastCall?.[1].signal.aborted).toBe(true)
  await act(async () => complete(Response.json({ results: [response] })))
  expect(node.querySelector('.excerpt')).toBeNull()
})

test('clip inputs parse hour, minute and second times precisely', () => {
  for (const n of [0, 0.09, 30, 91.23, 3599.999, 7200.001, 372005.12]) {
    expect(parseClock(clock(n, true))).toBeCloseTo(n, 3)
  }
  expect(clock(59.9999, true)).toBe('01:00.000')
  expect(parseClock('12.123')).toBeCloseTo(12.123)
  for (const bad of ['1:60', '2:99:23', '11.2345', '', '-1', '1e2']) expect(parseClock(bad)).toBeNull()
  expect(normalize('أَحْمد٣،')).toBe('احمد3')
})

test('editor previews with lead-in, adjusts boundaries and sends a precise clip export', async () => {
  const pause = vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {})
  const play = vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined)
  HTMLDialogElement.prototype.showModal = function () { this.open = true }
  HTMLDialogElement.prototype.close = function () { this.open = false }
  try {
    await open()
    send.mockResolvedValueOnce(Response.json({ results: [{ ...response, start: 3.2, end: 3.9 }] }))
    const picker = node.querySelector('input[type=file]')!
    Object.defineProperty(picker, 'files', { value: [new File(['test'], 'sample.wav')] })
    await act(async () => { picker.dispatchEvent(new Event('change', { bubbles: true })) })
    // Keep the waveform pending so the test also exercises the editor before peaks arrive.
    send.mockImplementationOnce(() => new Promise(() => {}))
    await act(async () => button(response.text).click())
    expect(send.mock.lastCall?.[0]).toBe('/api/waveform/20')
    expect(node.querySelector('video')?.currentTime).toBeCloseTo(.2)
    expect(play).toHaveBeenCalledTimes(1)
    const input = node.querySelector('input[aria-label="In time"]') as HTMLInputElement
    input.value = '00:02.400'
    act(() => { input.dispatchEvent(new Event('focusout', { bubbles: true })) })
    act(() => button('Preview').click())
    expect(node.querySelector('video')?.currentTime).toBeCloseTo(2.4)
    act(() => button('Export clip').click())
    expect(pause).toHaveBeenCalled()
    send.mockResolvedValueOnce(Response.json({ detail: 'File changed' }, { status: 400 }))
    await act(async () => button('Download WAV').click())
    expect(send.mock.lastCall?.[0]).toBe('/api/clips/export')
    expect(JSON.parse(send.mock.lastCall?.[1].body)).toEqual({ file_id: 20, start: 2.4, end: 3.9, format: 'wav' })
    expect(node.querySelector('dialog [role=alert]')?.textContent).toBe('File changed')
    act(() => root.render(null))
  } finally { vi.restoreAllMocks() }
})

test('mic permission denied shows an actionable upload alternative', async () => {
  await open()
  vi.stubGlobal('MediaRecorder', class {})
  Object.defineProperty(navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: () => Promise.reject(new Error('access denied')) },
  })
  await act(async () => (node.querySelector('[aria-label="Record a spoken search"]') as HTMLButtonElement).click())
  expect(node.querySelector('[role=alert]')?.textContent).toContain('upload')
  expect(node.querySelector('[aria-label="Upload query clip"]')).toBeTruthy()
})

test('example searches only appear in the demo scope and run on click', async () => {
  send.mockResolvedValueOnce(Response.json({
    folders: [folder, { id: 23, path: '/media/Demo', demo: true }],
    files: [file, { ...file, id: 24, folder_id: 23, name: 'Podcast.flac' }], job: null, model_ready: true, device: 'cpu',
  }))
  await act(async () => root.render(<App />))
  expect(button('satellite')).toBeTruthy()
  act(() => button('interviews').click())
  expect(node.querySelector('.examples')).toBeNull()
  act(() => button('Demo').click())
  const filter = node.querySelector('.filter') as HTMLSelectElement
  function choose(id: string) {
    filter.value = id
    filter.dispatchEvent(new Event('change', { bubbles: true }))
  }
  act(() => choose('24'))
  expect(node.querySelector('.examples')).toBeNull()
  act(() => choose(''))
  expect(send).toHaveBeenCalledTimes(1)
  send.mockResolvedValueOnce(Response.json({ results: [] }))
  await act(async () => button('satellite').click())
  expect(send.mock.lastCall?.[0]).toBe('/api/search/text')
  expect(JSON.parse(send.mock.lastCall?.[1].body)).toMatchObject({ query: 'satellite', folder_id: 23 })
  expect(node.querySelector('.examples')).toBeNull()
  act(() => { document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })) })
  send.mockResolvedValueOnce(new Response('FLAC'))
  send.mockResolvedValueOnce(Response.json({ results: [] }))
  await act(async () => button('Casa Branca').click())
  expect(send.mock.calls.at(-2)?.[0]).toBe('/api/examples/casa-branca')
  expect(send.mock.lastCall?.[0]).toBe('/api/search/audio')
  expect(send.mock.lastCall?.[1].body.get('audio').name).toBe('Casa Branca.flac')
  expect(send.mock.lastCall?.[1].body.get('folder_id')).toBe('23')
})
