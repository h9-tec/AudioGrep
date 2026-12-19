import { useEffect, useRef, useState, type RefObject } from 'react'
import { ArrowUp, AudioLines, FileAudio2, LoaderCircle, Mic, Search, Square, Upload, X } from 'lucide-react'
import type { Query } from './api'

interface SearchProps {
  input: RefObject<HTMLInputElement>
  busy: boolean
  disabled: boolean
  draft: string
  audio: File | null
  mutePreview: () => void
  edit: (text: string) => void
  run: (value: Query) => void
  clear: () => void
  onError: (message: string) => void
}

export function SearchBar({ input, mutePreview, busy, disabled, draft, audio, edit, run, clear, onError }: SearchProps) {
  const picker = useRef<HTMLInputElement>(null)
  const recorder = useRef<MediaRecorder | null>(null)
  const [mic, setMic] = useState<'off' | 'asking' | 'on'>('off')
  const [elapsed, setElapsed] = useState(0)
  const [drag, setDrag] = useState(false)
  const session = useRef(0)
  const runLatest = useRef(run)
  runLatest.current = run

  function discard() {
    session.current++
    const rec = recorder.current
    if (rec) {
      rec.stream.getTracks().forEach(t => t.stop())
      if (rec.state !== 'inactive') rec.stop()
      recorder.current = null
    }
  }
  function cancel() {
    discard()
    setMic('off')
  }
  useEffect(() => discard, [])
  useEffect(() => {
    if (mic === 'off') return
    const started = performance.now()
    const timer = setInterval(() => {
      if (mic === 'on') {
        const seconds = (performance.now() - started) / 1000
        setElapsed(seconds)
        if (seconds >= 7.7 && recorder.current?.state === 'recording') recorder.current.stop()
      }
    }, 50)
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        cancel()
        event.stopPropagation()
      }
    }
    document.addEventListener('keydown', onKey, true)
    return () => {
      clearInterval(timer)
      document.removeEventListener('keydown', onKey, true)
    }
  }, [mic])

  async function record() {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      return onError('Recording needs microphone access on localhost. You can also upload a short clip.')
    }
    mutePreview()
    const id = ++session.current
    setMic('asking')
    setElapsed(0)
    onError('')
    let stream: MediaStream | undefined
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      if (session.current !== id) {
        stream.getTracks().forEach(t => t.stop())
        return
      }
      const rec = new MediaRecorder(stream)
      recorder.current = rec
      const chunks: Blob[] = []
      rec.ondataavailable = e => { if (e.data.size) chunks.push(e.data) }
      rec.onerror = () => {
        if (session.current !== id) return
        cancel()
        onError('Recording stopped. Check your microphone or upload a clip.')
      }
      rec.onstop = () => {
        rec.stream.getTracks().forEach(t => t.stop())
        if (id !== session.current) return
        recorder.current = null
        setMic('off')
        if (!chunks.length) return onError('No sound was recorded. Try again.')
        const ext = rec.mimeType.includes('mp4') ? 'm4a' : rec.mimeType.includes('ogg') ? 'ogg' : 'webm'
        runLatest.current(new File(chunks, 'Voice query.' + ext, { type: rec.mimeType }))
      }
      rec.start()
      setMic('on')
    } catch {
      stream?.getTracks().forEach(t => t.stop())
      if (session.current !== id) return
      cancel()
      onError('Microphone unavailable. Check the browser permission or upload a short clip.')
    }
  }

  return <form className={'search-box' + (drag ? ' drag' : '')}
    onDragOver={event => {
      event.preventDefault()
      if (!disabled && mic === 'off' && event.dataTransfer.types.includes('Files')) setDrag(true)
    }}
    onDragLeave={event => {
      if (!(event.relatedTarget instanceof Node) || !event.currentTarget.contains(event.relatedTarget)) setDrag(false)
    }}
    onDrop={event => {
      event.preventDefault()
      setDrag(false)
      const file = event.dataTransfer.files[0]
      if (file && !disabled && mic === 'off') run(file)
    }}
    onSubmit={event => {
      event.preventDefault()
      if (mic === 'off' && !busy && !disabled && (audio || draft.trim())) run(audio || draft.trim())
    }}>
    {mic !== 'off' ?
      <div className="recording">
        <button type="button" className="icon" onClick={cancel} aria-label="Cancel recording"><X /></button>
        {mic === 'asking' ? <span>Allow microphone access…</span> :
          <>
            <span className="record-dot" /><span>Listening <em>{elapsed.toFixed(1)} / 8s</em></span>
            <button type="button" className="secondary" disabled={elapsed < .35} onClick={() => recorder.current?.stop()}>
              <Square size={13} fill="currentColor" /> Search
            </button>
          </>}
      </div> :
      <>
        {busy ? <LoaderCircle className="spin" /> : audio ? <AudioLines /> : <Search />}
        <input type="search" ref={input} dir="auto" aria-label="Search recordings" disabled={disabled}
          placeholder={audio ? audio.name : 'Search words or phrases…'} value={draft}
          onChange={e => edit(e.target.value)} autoComplete="off" maxLength={256} />
        {(audio || draft || busy) &&
          <button type="button" className="icon" title="Clear search" aria-label="Clear search" onClick={() => {
            clear()
            input.current?.focus()
          }}><X /></button>}
        <div className="split" />
        <input hidden type="file" ref={picker} accept="audio/*,.webm,.m4a,.ogg,.opus,.flac,.wav,.mp3" onChange={e => {
          const file = e.currentTarget.files?.[0]
          if (file) run(file)
          e.currentTarget.value = ''
        }}/>
        <button type="button" disabled={disabled} className="icon" title="Upload a 0.3–8 second audio sample"
          aria-label="Upload query clip" onClick={() => picker.current?.click()}><Upload /></button>
        <button type="button" disabled={disabled} className="icon" title="Record a spoken search"
          aria-label="Record a spoken search" onClick={record}><Mic /></button>
        <button className="icon primary submit-search" disabled={disabled || busy || !(audio || draft.trim())}
          aria-label="Search" title="Search"><ArrowUp /></button>
      </>}
    {drag && <div className="drag-target"><FileAudio2 />Drop a 0.3–8 second clip to search</div>}
  </form>
}
