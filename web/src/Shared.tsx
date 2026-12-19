import { useEffect, useRef, useState, type ReactNode } from 'react'
import { FolderOpen, LoaderCircle, X } from 'lucide-react'
import { normalize } from './helpers'

export function Modal({ title, children, close, busy = false }: {
  title: string; children: ReactNode; close: () => void; busy?: boolean
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = ref.current!
    dialog.showModal()
    const focus = dialog.querySelector<HTMLInputElement>('[data-initial-focus]') || dialog.querySelector('input')
    focus?.focus()
    return () => dialog.close()
  }, [])
  return (
    <dialog ref={ref} aria-label={title} onCancel={e => { e.preventDefault(); if (!busy) close() }}
      onClick={e => { if (e.target === ref.current && !busy) close() }}>
      <section>
        <div className="dialog-title">
          <h2>{title}</h2>
          <button className="icon" onClick={close} aria-label="Close dialog" disabled={busy}><X /></button>
        </div>
        {children}
      </section>
    </dialog>
  )
}

export function KeyboardGuide({ close }: { close: () => void }) {
  return <Modal title="Keyboard shortcuts" close={close}>
    <dl className="shortcuts">
      {[
        ['Focus search', '/'], ['Clear search', 'Esc'], ['Play or pause', 'Space'],
        ['Skip three seconds', '← / →'], ['Set clip start', 'I'],
        ['Set clip end', 'O'], ['Loop selection', 'L'], ['Show shortcuts', '?'],
      ].map(([label, key]) => <div key={label}><dt>{label}</dt><dd><kbd>{key}</kbd></dd></div>)}
    </dl>
  </Modal>
}

export function ImportDialog({ busy, submit, close, error, first, initialQuery }: {
  busy: boolean; submit: (path: string | undefined, query: string) => void; close: () => void
  error: string; first: boolean; initialQuery: string
}) {
  const [path, setPath] = useState('')
  const [query, setQuery] = useState(initialQuery)
  return <Modal title="Add a folder" busy={busy} close={close}>
    <p>Search as recordings are processed, including those in subfolders.</p>
    <label className="field">Search phrase (optional)
      <input type="search" dir="auto" maxLength={256} autoComplete="off" disabled={busy}
        placeholder="Word or phrase to find…" value={query} onChange={e => setQuery(e.target.value)} />
    </label>
    <button className="secondary wide" disabled={busy} onClick={() => submit(undefined, query.trim())}>
      {busy ? <LoaderCircle className="spin" /> : <FolderOpen />} Browse folders
    </button>
    <form onSubmit={e => { e.preventDefault(); if (path.trim()) submit(path.trim(), query.trim()) }}>
      <label className="field">Or enter a local folder path
        <input data-initial-focus value={path} onChange={e => setPath(e.target.value)} required disabled={busy}
          placeholder="/home/you/Recordings" autoComplete="off" />
      </label>
      {first && <p className="hint">First import downloads the speech model. Your media stays on this device.</p>}
      {error && <p role="alert" className="warning">{error}</p>}
      <footer><button type="button" onClick={close} disabled={busy}>Cancel</button>
        <button className="primary" disabled={busy || !path.trim()}>{query.trim() ? 'Search folder' : 'Add folder'}</button></footer>
    </form>
  </Modal>
}

export function Excerpt({ text, query }: { text: string; query: string }) {
  const tokens = new Set(query.split(/\s+/).map(normalize).filter(Boolean))
  return <span dir="auto" className="excerpt">
    {text.split(/(\s+)/).map((word, n) => tokens.has(normalize(word)) ? <mark key={n}>{word}</mark> : word)}
  </span>
}

// The first-run illustration evokes a clipped waveform. It is decorative, never library data.
export function ClipIllustration() {
  const pulses = [[63, 28, 22], [108, 40, 12], [141, 45, 16], [213, 91, 27],
    [264, 63, 23], [315, 84, 26], [385, 24, 13], [421, 38, 27], [479, 22, 16]]
  const bars = Array.from({ length: 135 }, (_, i) => {
    const x = i * 4 + 2
    const amplitude = pulses.reduce((sum, [cx, height, spread]) =>
      sum + height * Math.exp(-(((x - cx) / spread) ** 2)), 0)
    const h = 1.4 + amplitude * (0.24 + 0.70 * Math.sin(65.11 * i + Math.sin(i * .17)) ** 2)
    return <path key={i} d={'M' + x + ' ' + (114 - h) + 'v' + h * 2} />
  })
  return <svg className="illustration" viewBox="0 0 540 228" aria-hidden="true" fill="none">
    <defs>
      <linearGradient id="clip" gradientUnits="userSpaceOnUse" x1="174" x2="355">
        <stop stopColor="#7f96ff" /><stop offset=".48" stopColor="#9adefa" /><stop offset="1" stopColor="#70baff" />
      </linearGradient>
      <linearGradient id="outer" gradientUnits="userSpaceOnUse" x1="0" x2="540">
        <stop stopColor="#435270" stopOpacity=".6" /><stop offset=".21" stopColor="#505c79" />
        <stop offset=".68" stopColor="#505c79" /><stop offset="1" stopColor="#435270" stopOpacity=".6" />
      </linearGradient>
      <pattern id="dots" width="14" height="14" patternUnits="userSpaceOnUse">
        <circle r="1" cx="7" cy="7" fill="#859ccc" opacity=".24" />
      </pattern>
      <clipPath id="selection"><rect x="174" y="10" width="181" height="208" /></clipPath>
    </defs>
    <rect x="20" y="18" width="500" height="192" fill="url(#dots)" />
    <path stroke="#798eaf" opacity=".35" d="M7 114h526" strokeDasharray="2 3"/>
    <rect x="174" y="12" width="181" height="204" fill="#6184ff" opacity=".13" />
    <g stroke="url(#outer)" strokeWidth="2.5" strokeLinecap="round"><g>{bars}</g></g>
    <g stroke="url(#clip)" strokeWidth="2.5" strokeLinecap="round" clipPath="url(#selection)">{bars}</g>
    <path d="M174 12V216M355 12V216" stroke="#87a5ff" strokeWidth="1.8" />
    <path fill="#87a5ff" d="M173 12h-9v23l9 6zM356 216h9v-23l-9-6z" />
    <path d="M275 35V194" stroke="#e8f1ff" opacity=".85" />
    <path d="M270 28h10v6l-5 5-5-5z" fill="#e8f1ff" />
  </svg>
}
