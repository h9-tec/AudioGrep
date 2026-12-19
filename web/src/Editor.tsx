import { useEffect, useRef, useState } from 'react'
import { Download, FastForward, Focus, LoaderCircle, Maximize2, Minus, Pause, Play, Plus,
  Repeat2, Rewind, Scissors, X } from 'lucide-react'
import WaveSurfer from 'wavesurfer.js'
import Regions, { type Region } from 'wavesurfer.js/dist/plugins/regions.esm.js'
import Timeline from 'wavesurfer.js/dist/plugins/timeline.esm.js'
import { api, exportClip, type ClipFormat, type Selection } from './api'
import { clock, message, parseClock } from './helpers'
import { Modal } from './Shared'

function Boundary({ label, value, change }: { label: string; value: number; change: (t: number) => void }) {
  const [text, setText] = useState(clock(value, true))
  useEffect(() => setText(clock(value, true)), [value])
  return <label className="boundary">{label}
    <input value={text} aria-label={label + ' time'}
      onChange={e => setText(e.target.value)}
      onFocus={e => e.target.select()}
      onKeyDown={e => {
        if (e.key === 'Enter') e.currentTarget.blur()
        if (e.key === 'Escape') {
          e.stopPropagation()
          e.currentTarget.value = clock(value, true)
          e.currentTarget.blur()
        }
      }}
      onBlur={e => {
        const t = parseClock(e.currentTarget.value)
        setText(clock(value, true))
        if (t !== null) change(t)
      }} />
  </label>
}

interface EditorProps {
  selection: Selection
  close: () => void
}

export function Editor({ selection, close }: EditorProps) {
  const { file, playOnOpen, isMatch } = selection
  const { duration } = file
  const media = useRef<HTMLVideoElement>(null)
  const container = useRef<HTMLDivElement>(null)
  const wave = useRef<WaveSurfer | null>(null)
  const region = useRef<Region | null>(null)
  const start = Math.max(0, Math.min(selection.start, duration - .01))
  const end = Math.min(duration, Math.max(start + .01, selection.end))
  const previewStart = isMatch ? Math.max(0, start - 3) : start
  const [clip, setClip] = useState({ start, end })
  const [time, setTime] = useState(previewStart)
  const [loading, setLoading] = useState(true)
  const [playing, setPlaying] = useState(false)
  const [loop, setLoop] = useState(false)
  const [error, setError] = useState('')
  const [exporting, setExporting] = useState(false)
  const [showExport, setShowExport] = useState(false)
  const [exportError, setExportError] = useState('')
  const [format, setFormat] = useState<ClipFormat>(file.video ? 'mp4' : 'wav')
  const stopAt = useRef<number | null>(isMatch ? Math.min(duration, end + 3) : null)
  const source = '/api/media/' + file.id

  const play = () => media.current?.play().catch(e => {
    if (e.name !== 'AbortError') setError('Playback is unavailable. Check the source file or try playing again.')
  })

  function seek(t: number) {
    const next = Math.min(duration, Math.max(0, t))
    if (wave.current) wave.current.setTime(next)
    else if (media.current) media.current.currentTime = next
    setTime(next)
  }

  function center() {
    const ws = wave.current
    if (ws) {
      const width = ws.getWidth()
      const visible = width / Math.max(ws.options.minPxPerSec || 0, width / duration)
      ws.setScrollTime(Math.max(0, (clip.start + clip.end - visible) / 2))
    }
  }

  useEffect(() => {
    const node = media.current!
    const controller = new AbortController()
    node.currentTime = previewStart
    if (playOnOpen) play()
    api<{ peaks: number[]; duration: number }>('/waveform/' + file.id, { signal: controller.signal }).then(data => {
      if (controller.signal.aborted || !container.current) return
      const regions = Regions.create()
      const timeline = Timeline.create({
        height: 17, formatTimeCallback: t => clock(t),
        style: { fontSize: '10px', color: '#acb5cb', fontVariantNumeric: 'tabular-nums' },
      })
      const ws = WaveSurfer.create({
        container: container.current, media: node, url: node.src, peaks: [data.peaks], duration: data.duration,
        height: 70, cursorColor: '#fff', cursorWidth: 2, barWidth: 2, barGap: 1, barRadius: 1,
        barMinHeight: 1, waveColor: '#828eaa', progressColor: '#91cdff',
        minPxPerSec: Math.min(70, 280000 / duration), plugins: [regions, timeline],
      })
      wave.current = ws
      ws.on('ready', () => {
        region.current = regions.addRegion({
          start, end, drag: true, resize: true, color: 'rgba(90, 139, 255, .33)',
          minLength: Math.min(.05, end - start),
        })
        center()
        setLoading(false)
      })
      ws.on('interaction', () => { stopAt.current = null })
      ws.on('error', err => { setError(message(err)); setLoading(false) })
      regions.on('region-update', r => {
        stopAt.current = null
        setClip({ start: r.start, end: r.end })
      })
    }).catch(e => {
      if (!controller.signal.aborted) {
        setError(message(e))
        setLoading(false)
      }
    })
    return () => {
      controller.abort()
      wave.current?.destroy()
      node.pause()
    }
    // The parent remounts the editor for every newly selected time range.
  }, [])

  function setBoundary(key: 'start' | 'end', value: number) {
    if (value < 0 || value > duration + .0005 ||
      (key === 'start' ? value >= clip.end : value <= clip.start)) {
      setError('Start must come before end. Both times must fit inside the recording.')
      return
    }
    const next = { ...clip, [key]: Math.min(duration, value) }
    region.current?.setOptions(next)
    setClip(next)
    stopAt.current = null
    setError('')
  }

  function togglePlayback() {
    const node = media.current!
    if (!node.paused) return node.pause()
    if (loop && (node.currentTime < clip.start || node.currentTime >= clip.end)) seek(clip.start)
    else if (node.ended) seek(0)
    setError('')
    play()
  }

  function loopSelection() {
    if (!loop) {
      stopAt.current = null
      seek(clip.start)
      play()
    }
    setLoop(!loop)
  }

  function preview() {
    stopAt.current = clip.end
    seek(clip.start)
    play()
  }

  function skip(delta: number) {
    stopAt.current = null
    seek(media.current!.currentTime + delta)
  }

  function zoom(factor: number) {
    const ws = wave.current
    if (!ws?.getDecodedData()) return
    const px = Math.max(ws.getWidth() / duration, ws.options.minPxPerSec || 0)
    ws.zoom(Math.max(ws.getWidth() / duration, Math.min(300, 600000 / duration, px * factor)))
    center()
  }

  useEffect(() => {
    const node = media.current!
    let frame: number
    let last = -1
    function update() {
      if (node.paused) return
      const t = node.currentTime
      if (loop && (t >= clip.end || t < clip.start - .05)) node.currentTime = clip.start
      else if (stopAt.current !== null && t >= stopAt.current) {
        stopAt.current = null
        node.pause()
        return
      }
      if (Math.abs(t - last) > .04) {
        last = t
        setTime(t)
      }
      frame = requestAnimationFrame(update)
    }
    if (playing) update()
    return () => cancelAnimationFrame(frame)
  }, [playing, clip, loop])

  useEffect(() => {
    function keyboard(e: KeyboardEvent) {
      if (e.ctrlKey || e.metaKey || e.altKey || document.querySelector('dialog[open],.recording') ||
        (e.target as HTMLElement).closest('input,textarea,select')) return
      const shortcuts: Record<string, () => void> = {
        ' ': togglePlayback, arrowleft: () => skip(-3), arrowright: () => skip(3),
        i: () => setBoundary('start', media.current!.currentTime),
        o: () => setBoundary('end', media.current!.currentTime),
        l: loopSelection,
      }
      const action = shortcuts[e.key.toLowerCase()]
      if (action && !(e.key === ' ' && (e.target as HTMLElement).closest('button:focus-visible'))) {
        e.preventDefault()
        action()
      }
    }
    document.addEventListener('keydown', keyboard)
    return () => document.removeEventListener('keydown', keyboard)
  })

  async function download() {
    setExporting(true)
    setExportError('')
    try {
      await exportClip(file, clip.start, clip.end, format)
      setShowExport(false)
    } catch (e) { setExportError(message(e)) }
    finally { setExporting(false) }
  }

  return <section aria-label="Clip editor" className="editor">
    <div className="editor-head">
      <Scissors />
      <strong className="truncate" title={file.path} dir="auto">{file.name}</strong>
      <span className="grow" />
      <button className="icon" onClick={() => zoom(.5)} title="Zoom out" aria-label="Zoom out"><Minus /></button>
      <button className="icon" onClick={() => zoom(2)} title="Zoom in" aria-label="Zoom in"><Plus /></button>
      <button className="icon" onClick={center} title="Show selection" aria-label="Show selection"><Focus /></button>
      <button className="icon" onClick={close} title="Close editor" aria-label="Close editor"><X /></button>
    </div>
    <div className="clip-layout">
      <div className="video" hidden={!file.video}>
        <video ref={media} src={source} preload="metadata" playsInline onClick={togglePlayback}
          onPause={() => setPlaying(false)} onPlay={() => setPlaying(true)}
          onEnded={() => { stopAt.current = null; if (loop) preview() }}
          onSeeked={e => setTime(e.currentTarget.currentTime)}
          onError={() => setError('Preview unavailable. Check the original file and refresh its folder.')} />
        <button className="icon" onClick={() => media.current!.requestFullscreen?.().catch(() => setError('Fullscreen is unavailable.'))}
          title="Fullscreen video" aria-label="Fullscreen video"><Maximize2 /></button>
      </div>
      <div className="wave" ref={container}>
        {loading && <div className="overlay"><LoaderCircle className="spin" /> Loading waveform…</div>}
      </div>
    </div>
    {error && <p role="alert" className="warning">{error}</p>}
    <div className="controls">
      <div className="transport">
        <button className="icon" title="Back 3 seconds" aria-label="Back 3 seconds" onClick={() => skip(-3)}><Rewind /></button>
        <button className="icon play" title={playing ? 'Pause' : 'Play'} aria-label={playing ? 'Pause' : 'Play'} onClick={togglePlayback}>
          {playing ? <Pause fill="currentColor" /> : <Play fill="currentColor" />}</button>
        <button className="icon" title="Forward 3 seconds" aria-label="Forward 3 seconds" onClick={() => skip(3)}><FastForward /></button>
        <button className="icon" title="Loop selection" aria-label="Loop selection" aria-pressed={loop} onClick={loopSelection}><Repeat2 /></button>
        <span className="counter">{clock(time)} <em>/ {clock(duration)}</em></span>
      </div>
      <div className="trim">
        <Boundary label="In" value={clip.start} change={t => setBoundary('start', t)} />
        <Boundary label="Out" value={clip.end} change={t => setBoundary('end', t)} />
        <button className="text-btn" onClick={preview} title="Play only the selected clip">Preview</button>
      </div>
      <button className="primary" onClick={() => {
        media.current!.pause(); setShowExport(true); setExportError('')
      }}><Download />Export clip</button>
    </div>
    {showExport && <Modal title="Export clip" close={() => setShowExport(false)} busy={exporting}>
      <p className="truncate" dir="auto">{file.name}</p>
      <p className="counter">{clock(clip.start, true)} – {clock(clip.end, true)}  ·  {(clip.end - clip.start).toFixed(2)}s</p>
      <label className="field">Format
        <select value={format} disabled={exporting} onChange={e => setFormat(e.target.value as ClipFormat)}>
          {file.video && <option value="mp4">MP4 video</option>}
          <option value="wav">WAV audio</option><option value="mp3">MP3 audio</option>
        </select>
      </label>
      {exportError && <p role="alert" className="warning">{exportError}</p>}
      <footer>
        <button onClick={() => setShowExport(false)} disabled={exporting}>Cancel</button>
        <button className="primary" disabled={exporting} onClick={download}>
          {exporting ? <LoaderCircle className="spin" /> : <Download />}
          {exporting ? 'Exporting…' : 'Download ' + format.toUpperCase()}
        </button>
      </footer>
    </Modal>}
  </section>
}
