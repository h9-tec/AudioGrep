import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AudioLines, Check, CircleAlert, FileAudio2, FileVideo2, Folder, FolderOpen, FolderPlus, Keyboard,
  LibraryBig, LoaderCircle, LockKeyhole, Menu, Play, RefreshCw, Search, SearchX, Trash2, X } from 'lucide-react'
import { api, json, search, spokenExample, type Folder as FolderInfo, type Job, type Library, type LiveSearch,
  type Match, type Query, type Recording, type Selection, type SpokenProgress } from './api'
import { clock, duration, folderName, message } from './helpers'
import { ClipIllustration, Excerpt, ImportDialog, KeyboardGuide, Modal } from './Shared'
import { SearchBar } from './SearchBar'
import { Editor } from './Editor'

const fileBatch = 100

export default function App() {
  const [library, setLibrary] = useState<Library>()
  const [folder, setFolder] = useState<number>()
  const [fileId, setFileId] = useState<number>()
  const [visibleCount, setVisibleCount] = useState(fileBatch)
  const [removing, setRemoving] = useState<FolderInfo>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [offline, setOffline] = useState(false)
  const [shortcuts, setShortcuts] = useState(false)
  const [imports, setImports] = useState(false)
  const [sidebar, setSidebar] = useState(false)
  const [draft, setDraft] = useState('')
  const [query, setQuery] = useState<Query>()
  const [matches, setMatches] = useState<Match[]>()
  const [searching, setSearching] = useState(false)
  const [watching, setWatching] = useState(false)
  const [interrupted, setInterrupted] = useState(false)
  const [voice, setVoice] = useState<SpokenProgress>()
  const [broad, setBroad] = useState(false)
  const [cascade, setCascade] = useState<boolean>()
  const [clipId, setClipId] = useState(0)
  const [clip, setClip] = useState<Selection>()
  const [cancelRequested, setCancelRequested] = useState('')
  const input = useRef<HTMLInputElement>(null)
  const pending = useRef<AbortController>()
  const seq = useRef(0)
  const latest = useRef(library)
  latest.current = library
  const lastRefresh = useRef(0)
  const refreshing = useRef(false)
  const priorityRequest = useRef(Promise.resolve())
  const requestedPriority = useRef<number | null>(null)
  const job = library?.job
  const running = job?.status === 'running'
  const folders = library?.folders || []
  const files = library?.files
  const ready = useMemo(() => files?.filter(f => f.status === 'ready') || [], [files])
  const byId = useMemo(() => new Map(files?.map(f => [f.id, f])), [files])
  const recordings = useRef(byId)
  recordings.current = byId
  const selectedFolder = folders.find(f => f.id === folder)
  const visible = useMemo(() => files?.filter(f => !folder || f.folder_id === folder) || [], [files, folder])
  const scopedFiles = useMemo(() => fileId ? visible.filter(f => f.id === fileId) : visible, [visible, fileId])
  const scanned = useMemo(() => scopedFiles.reduce((sum, f) =>
    sum + (f.status === 'ready' ? f.duration : f.searched_seconds || 0), 0), [scopedFiles])
  const coversJob = running && (!folder || folder === job.folder_id) &&
    (!fileId || scopedFiles.some(f => f.status === 'pending' || f.status === 'indexing'))
  // A direct spoken search can finish while background processing continues.
  const partial = watching || (coversJob && (!query || searching))
  const stopped = job?.status === 'cancelled' && (!folder || folder === job.folder_id)
  const voiceDone = voice && !watching && voice.total_files > 0 && voice.scanned_files >= voice.total_files && !interrupted
  const incomplete = !partial && !voiceDone && (interrupted || (voice && voice.scanned_files < voice.total_files) || scopedFiles.some(f =>
    f.status !== 'ready' && (!running || f.folder_id !== job.folder_id || f.status === 'missing' || f.status === 'error')))
  const activeFolder = running ? job.folder_id : undefined
  const canPrioritize = useCallback((f: Recording) => f.folder_id === activeFolder &&
    (f.status === 'pending' || f.status === 'indexing'), [activeFolder])
  // Avoid rebuilding thousands of options on every keystroke and live poll.
  const fileOptions = useMemo(() => visible
    .filter(f => f.status === 'ready' || canPrioritize(f) || f.searched_seconds || fileId === f.id)
    .map(f => <option key={f.id} value={f.id}>{f.name}{canPrioritize(f)
      ? (f.status === 'indexing' ? ' · Scanning' : ' · Search first') : ''}</option>),
  [visible, canPrioritize, fileId])
  const showExamples = !fileId && !query && !draft && !searching && !clip && folders.some(d =>
    d.demo && (!folder || folder === d.id) && ready.some(f => f.folder_id === d.id))
  const empty = library && !folders.length && !running

  const refresh = useCallback(async () => {
    const id = ++seq.current
    refreshing.current = true
    try {
      const snapshot = await api<Library>('/library')
      if (id !== seq.current) return
      lastRefresh.current = Date.now()
      setOffline(false)
      setLibrary(snapshot)
      if (snapshot.job?.status === 'failed') setError(snapshot.job.error || 'Import failed. Refresh your folder to retry.')
    } catch (e) {
      if (id === seq.current) { setError(message(e)); setOffline(true) }
    } finally {
      if (id === seq.current) refreshing.current = false
    }
  }, [])

  useEffect(() => {
    void refresh()
    return () => {
      seq.current++
      pending.current?.abort()
    }
  }, [refresh])

  // File lists can be large. Poll just the job until metadata needs a refresh.
  useEffect(() => {
    if (!running || offline) return
    const controller = new AbortController()
    const timer = setTimeout(async () => {
      try {
        const update = await api<Job>('/jobs/' + job.id, { signal: controller.signal })
        if (controller.signal.aborted) return
        const discovered = update.total > 0 && !job.total
        if (update.status !== 'running' || (!refreshing.current && (discovered || Date.now() - lastRefresh.current >= 5000))) {
          await refresh()
        } else {
          setLibrary(old => old?.job?.id === job.id ? { ...old, job: update } : old)
        }
      } catch {
        if (!controller.signal.aborted) void refresh()
      }
    }, 1100)
    return () => { controller.abort(); clearTimeout(timer) }
  }, [running, job, refresh, offline])

  function clearSearch() {
    pending.current?.abort()
    setQuery(undefined)
    setBroad(false)
    setDraft('')
    setMatches(undefined)
    setError('')
    setSearching(false)
    setWatching(false)
    setInterrupted(false)
    setVoice(undefined)
  }

  function run(value: Query, broadSearch = false, filter = { folder_id: folder, file_id: fileId }) {
    if (value instanceof File && value.size > 16 * 1024 * 1024) {
      setError('Choose an audio clip under 16 MB and up to 8 seconds long.')
      return
    }
    pending.current?.abort()
    const controller = new AbortController()
    pending.current = controller
    setError('')
    setQuery(value)
    setBroad(broadSearch)
    setDraft(typeof value === 'string' ? value : '')
    setMatches(undefined)
    setSearching(true)
    setWatching(false)
    setInterrupted(false)
    setVoice(undefined)
    setClip(undefined)
    const { signal } = controller
    let firstHit = true
    const publish = (hits: Match[], done = false) => {
      setMatches(hits)
      // A hit can beat the first metadata snapshot for a newly scanned recording.
      if (done || (!refreshing.current && (firstHit || Date.now() - lastRefresh.current > 1000) &&
          hits.some(hit => !recordings.current.get(hit.file_id)?.duration))) {
        void refresh()
      }
      if (hits.length) firstHit = false
    }
    const fail = (e: unknown) => {
      if (signal.aborted) return
      setError(message(e))
      setSearching(false)
      setWatching(false)
      setInterrupted(true)
    }
    search(value, filter, signal, broadSearch, cascade).then(result => {
      const livePath = result.live_id ? '/search/live/' + encodeURIComponent(result.live_id) : null
      let timer: ReturnType<typeof setTimeout>
      const release = () => {
        clearTimeout(timer)
        signal.removeEventListener('abort', release)
        if (livePath) void api(livePath, { method: 'DELETE' }).catch(() => {})
      }
      if (signal.aborted) return release()
      setSearching(false)
      publish(result.results)
      if (!livePath) return
      setWatching(true)
      signal.addEventListener('abort', release, { once: true })
      const quickUntil = Date.now() + 1500
      const poll = async () => {
        try {
          const snapshot = await api<LiveSearch>(livePath, { signal })
          if (signal.aborted) return
          publish(snapshot.results, snapshot.done)
          const { scanned_files, total_files, current } = snapshot
          if (scanned_files !== undefined && total_files !== undefined) setVoice({ scanned_files, total_files, current })
          if (snapshot.error) throw new Error(snapshot.error)
          if (snapshot.done) {
            setWatching(false)
            release()
          } else timer = setTimeout(poll, firstHit && Date.now() < quickUntil ? 80 : 700)
        } catch (e) {
          if (!signal.aborted) { release(); fail(e) }
        }
      }
      timer = setTimeout(poll, 50)
    }).catch(fail)
  }

  async function searchExample() {
    const controller = new AbortController()
    pending.current = controller
    setSearching(true)
    setError('')
    try {
      const example = await spokenExample(controller.signal)
      if (!controller.signal.aborted) run(example)
    } catch (e) {
      if (!controller.signal.aborted) {
        setError(message(e))
        setSearching(false)
      }
    }
  }

  function openClip(selection: Selection) {
    setClipId(n => n + 1)
    setClip(selection)
  }

  function prioritize(fileId: number | null) {
    if (!running) return
    requestedPriority.current = fileId
    priorityRequest.current = priorityRequest.current.then(async () => {
      if (requestedPriority.current !== fileId || latest.current?.job?.id !== job.id) return
      try {
        const update = await api<Job>('/jobs/' + job.id + '/priority', json({ file_id: fileId }))
        if (requestedPriority.current === fileId) {
          setLibrary(old => old?.job?.id === job.id && old.job.status === 'running'
            ? { ...old, job: update } : old)
        }
      } catch (e) {
        if (requestedPriority.current === fileId && latest.current?.job?.status === 'running') setError(message(e))
      }
    })
  }

  function changeScope(scope?: number, id?: number) {
    setVisibleCount(fileBatch)
    const selected = id ? byId.get(id) : undefined
    if (selected && canPrioritize(selected)) prioritize(selected.id)
    else if (job?.priority_file_id || requestedPriority.current) prioritize(null)
    setSidebar(false)
    setFolder(scope)
    setFileId(id)
    if (query) run(query, broad, { folder_id: scope, file_id: id })
    else {
      if (searching) clearSearch()
      setClip(undefined)
    }
  }

  useEffect(() => {
    function keyboard(e: KeyboardEvent) {
      if (e.metaKey || e.ctrlKey || e.altKey || document.querySelector('dialog[open],.recording')) return
      if (e.key === 'Escape') {
        if (sidebar) setSidebar(false)
        else if (draft || query || searching) clearSearch()
        else setClip(undefined)
        return
      }
      if ((e.target as HTMLElement).closest('input,textarea,select')) return
      if (e.key === '/' && input.current) {
        e.preventDefault()
        input.current.focus()
      } else if (e.key === '?') setShortcuts(true)
    }
    document.addEventListener('keydown', keyboard)
    return () => document.removeEventListener('keydown', keyboard)
  })

  const add = () => {
    setError('')
    setImports(true)
    setSidebar(false)
  }

  async function importFolder(path?: string, phrase = draft.trim(), folder_id?: number) {
    setBusy(true)
    setError('')
    try {
      const job = await api<Job | undefined>('/library/import', json({ path, folder_id }))
      if (job) {
        setVisibleCount(fileBatch)
        setImports(false)
        setFolder(job.folder_id)
        setFileId(undefined)
        setClip(undefined)
        requestedPriority.current = null
        clearSearch()
        setLibrary(old => old && { ...old, job })
        if (phrase) run(phrase, broad && phrase === query, { folder_id: job.folder_id, file_id: undefined })
        await refresh()
      }
    } catch (e) {
      if (!folder_id) setImports(true)
      setError(message(e))
    } finally { setBusy(false) }
  }

  async function remove() {
    if (!removing) return
    setBusy(true)
    try {
      await api('/library/' + removing.id, { method: 'DELETE' })
      setFolder(undefined)
      setFileId(undefined)
      setClip(undefined)
      clearSearch()
      await refresh()
    } catch (e) { setError(message(e)) }
    finally { setBusy(false); setRemoving(undefined) }
  }

  async function cancel(id: string) {
    setCancelRequested(id)
    try {
      await api('/jobs/' + id + '/cancel', { method: 'POST' })
      await refresh()
    } catch (e) { setError(message(e)); setCancelRequested('') }
  }

  return <div className="shell">
    <header className="masthead">
      {!empty && library && <button className="icon menu" aria-label="Show folders" onClick={() => setSidebar(true)}><Menu /></button>}
      <div className="brand"><img src="/mark.svg" width="35" height="35" alt="" />AudioGrep</div>
      <span className="grow" />
      <span className="local" title={library?.device}><LockKeyhole /> Local workspace</span>
      <button className="icon" title="Keyboard shortcuts" aria-label="Keyboard shortcuts" onClick={() => setShortcuts(true)}><Keyboard /></button>
    </header>
    {error && !imports && <div role="alert" className="alert">
      <CircleAlert /><span>{error}</span>
      {!library || offline ? <button onClick={() => { setError(''); refresh() }}>Retry</button> :
        <button className="icon" aria-label="Dismiss" onClick={() => setError('')}><X /></button>}
    </div>}
    {!library && !error && <div className="center"><LoaderCircle className="spin" />Opening library…</div>}
    {empty && <main className="welcome">
      <ClipIllustration />
      <h1>Find the exact moment</h1>
      <p>Type what you want to hear, then choose your recordings. Matches appear as AudioGrep scans the folder.</p>
      <form className="welcome-search" onSubmit={e => { e.preventDefault(); if (!busy) importFolder() }}>
        <label className="search-box">
          <Search />
          <input type="search" aria-label="Search phrase (optional)" ref={input} dir="auto"
            value={draft} onChange={e => setDraft(e.target.value)} maxLength={256} disabled={busy}
            placeholder="Word or phrase to find (optional)" autoComplete="off" />
        </label>
        <div className="actions">
          <button className="primary" disabled={busy}>
            {busy ? <LoaderCircle className="spin" /> : <FolderOpen />}
            {draft.trim() ? 'Choose folder to search' : 'Choose folder'}
          </button>
          <button className="secondary" type="button" disabled={busy} onClick={add}>Enter folder path</button>
        </div>
      </form>
      <small>{library.model_ready ? 'The speech model is ready for offline use.' : 'First import downloads the speech model.'} Your files stay on this device.</small>
    </main>}
    {!empty && library && <div className="workspace">
      {sidebar && <button className="scrim" onClick={() => setSidebar(false)} aria-label="Hide folders" />}
      <aside className={sidebar ? 'open' : ''}>
        <button className="nav-item" aria-pressed={!folder} onClick={() => changeScope()}>
          <LibraryBig />All recordings<span className="grow" /><span>{library.files.length}</span>
        </button>
        <h3>Folders</h3>
        <div className="folders">
          {folders.map(d => <div className={'folder' + (d.id === folder ? ' active' : '')} key={d.id}>
            <button title={d.path} onClick={() => changeScope(d.id)} aria-pressed={d.id === folder}>
              <Folder /><bdi className="truncate">{folderName(d.path)}</bdi>
            </button>
            <button className="icon" title="Refresh folder" aria-label={'Refresh ' + folderName(d.path)} disabled={running || busy}
              onClick={() => { setSidebar(false); importFolder(undefined, draft.trim(), d.id) }}><RefreshCw /></button>
            <button className="icon" title="Remove from library" aria-label={'Remove ' + folderName(d.path)} disabled={running || busy}
              onClick={() => setRemoving(d)}><Trash2 /></button>
          </div>)}
        </div>
        <button className="nav-item" onClick={add} disabled={busy || running}><FolderPlus />Add folder</button>
        <span className="grow" />
        <div className="footnote"><AudioLines /><span>{ready.length} indexed<br/>{library.device} · Local search</span></div>
      </aside>
      <main className="browser">
        <SearchBar mutePreview={() => document.querySelector('video')?.pause()} input={input} busy={searching} disabled={!running && !ready.length && !scanned} run={run} onError={setError}
          clear={clearSearch} draft={draft} edit={value => {
            if (query || searching) clearSearch()
            setDraft(value)
          }} audio={query instanceof File ? query : null} />
        {showExamples && <div className="examples">
          <span>Try a search</span>
          <button onClick={() => run('satellite')} title="Search for the word satellite"><Search />satellite</button>
          <button onClick={searchExample} title="Search with a recording of Casa Branca"><AudioLines />Casa Branca</button>
        </div>}
        {running && <div className="import-status" role="status">
          <LoaderCircle className="spin" /><span className="truncate">
            <strong>{job.total ? job.completed + ' / ' + job.total + ' files' : 'Scanning folder…'}</strong>
            {job.voice_scan ? 'Searching by sound during import' :
              job.current || (!library.model_ready ? 'Preparing the speech model…' : 'Processing recordings…')}
          </span>
          <span className="grow" />
          <button className="text-btn" disabled={job.id === cancelRequested} onClick={() => cancel(job.id)}>
            {job.id === cancelRequested ? 'Stopping…' : 'Cancel import'}
          </button>
          <progress aria-label="Files processed" value={job.total ? job.completed : undefined} max={Math.max(1, job.total)} />
        </div>}
        {coversJob && <label className="early-exit">
          <input type="checkbox" checked={cascade ?? library.cascade ?? false}
            disabled={query instanceof File && (searching || watching)}
            onChange={e => setCascade(e.target.checked)} />
          <span>Use early exit for spoken scans <small>Experimental · May miss matches</small></span>
        </label>}
        {(partial || incomplete || voiceDone) && <div className="coverage">
          {partial ? <>
            <span className="live-dot" />
            {query instanceof File ? <span className="truncate">Live results · {voice?.total_files
              ? voice.scanned_files + ' / ' + voice.total_files + ' files searched'
              : 'Preparing spoken search…'}{voice?.current && <> · <bdi>{voice.current}</bdi></>}</span> :
              <span>{query ? 'Live results' : 'Ready to search'}{scanned > 0 ? ' · ' + duration(scanned) + ' searchable' : ''}.
                {' '}{query ? 'More matches can appear as the scan continues.' : 'Choose a queued recording to search it first.'}</span>}
          </> : voiceDone ? <span>Spoken search complete · {voice.scanned_files} {voice.scanned_files === 1 ? 'file' : 'files'} searched</span>
            : <span>{interrupted ? 'Search interrupted. Submit the search again to retry.' :
            (stopped ? 'Scan cancelled. ' : 'Partial coverage. ') + 'Refresh the folder to check unprocessed recordings.'}</span>}
        </div>}

        <div className="heading">
          <h1 className="truncate" aria-live="polite">{matches ? matches.length + (matches.length === 100 ? '+' : '') +
            (matches.length === 1 ? ' match' : ' matches') + (partial ? ' so far' : '') :
            searching ? 'Searching…' : selectedFolder ? <bdi>{folderName(selectedFolder.path)}</bdi> : 'All recordings'}</h1>
          {!matches && !searching && !partial && scanned > 0 && <span className="muted">{duration(scanned)}</span>}
          <span className="grow" />
          <select className="filter" aria-label="Filter by recording" value={fileId || ''} onChange={e => changeScope(folder, Number(e.target.value) || undefined)}>
            <option value="">{selectedFolder ? 'Entire folder' : 'All files'}</option>
            {fileOptions}
          </select>
        </div>
        {matches && query && <div className="broaden">
          {typeof query === 'string' ? <>
            <span>{broad ? 'Including similar spellings' : 'Exact spelling'}</span>
            <button className="text-btn" onClick={() => run(query, !broad)}>
              {broad ? 'Show exact spelling only' : 'Include similar spellings'}
            </button>
          </> : <>
            <span>{broad ? 'Weaker matches may include similar sounds.' : 'Searching by pronunciation'}</span>
            <button className="text-btn" onClick={() => run(query, !broad)}>
              {broad ? 'Show close matches only' : 'Include weaker matches'}
            </button>
          </>}
        </div>}
        <div className="list" key={String(folder) + '-' + fileId + '-' + Boolean(matches)}>
          {searching ? <div className="center"><LoaderCircle className="spin" />Searching recordings…</div> :
            matches ? !matches.length ? <div className="center">
              {partial ? <><LoaderCircle className="spin" /><strong>Listening for matches…</strong>Results will appear here as recordings are searched.</>
                : incomplete ? <><SearchX /><strong>No matches in the part searched</strong></>
                : <><SearchX /><strong>No matches found</strong>
                  {query instanceof File ? 'Try another pronunciation or choose a longer clip.' : 'Try a shorter phrase or record its pronunciation.'}</>}
            </div> : matches.map(m => {
              const file = byId.get(m.file_id)
              const key = [m.file_id, m.start, m.end].join('/')
              if (!file?.duration) return <div className="row" key={key}><LoaderCircle className="spin" />
                <span className="info"><bdi className="truncate">{m.file}</bdi>
                  <Excerpt text={m.text} query={typeof query === 'string' ? query : ''} />
                  <small>Preparing preview…</small>
                </span><span className="time">{clock(m.start, true)}</span></div>
              const selected = clip?.isMatch && clip.file.id === file.id && clip.start === m.start
              return <button className="row" key={key} aria-pressed={Boolean(selected)}
                onClick={() => openClip({ file, start: m.start, end: m.end, isMatch: true, playOnOpen: true })}>
                <span className="row-play"><Play fill="currentColor" /></span>
                <span className="info">
                  <bdi className="truncate">{file.name}</bdi>
                  {m.text ? <Excerpt text={m.text} query={typeof query === 'string' ? query : ''} />
                    : <small>Matched by sound</small>}
                  {m.matched_by.includes('captions') && <small className="mobile-source">Captions</small>}
                </span>
                <span className="evidence">{m.matched_by.join(' + ')}</span>
                <span className="time">{clock(m.start, true)}</span>
              </button>
            }) : !visible.length ? <div className="center"><FolderOpen />
              {running ? 'Looking for recordings…' : 'No recordings in this folder. Add another folder or refresh to scan again.'}</div> :
              scopedFiles.slice(0, visibleCount).map(f => <button className="row" key={f.id} title={canPrioritize(f) ? 'Prioritize this recording' : f.path}
                aria-pressed={clip?.file.id === f.id || job?.priority_file_id === f.id} disabled={f.status !== 'ready' && !canPrioritize(f)}
                onClick={() => canPrioritize(f) ? changeScope(folder, f.id) :
                  openClip({ file: f, start: 0, end: Math.min(10, f.duration), isMatch: false, playOnOpen: false })}>
                <span className={'file-icon' + (f.video ? ' film' : '')}>{f.video ? <FileVideo2 /> : <FileAudio2 />}</span>
                <span className="info"><bdi className="truncate">{f.name}</bdi>
                  {f.error ? <small className="warning">{f.error}</small> :
                    <small className="truncate" dir="auto">{f.path}</small>}</span>
                <span className={'state' + (canPrioritize(f) ? ' queued' : '')}>
                  {f.status === 'ready' && <Check />}
                  {canPrioritize(f) ? job?.priority_file_id === f.id ? 'Priority' : f.status === 'pending' ? 'Search first' : 'Scanning'
                    : f.captions && f.status === 'ready' ? 'Captions' : f.status}
                </span>
                <span className="time">{f.duration > 0 && clock(f.duration)}</span>
              </button>)}
          {!matches && !searching && scopedFiles.length > visibleCount &&
            <button className="text-btn" onClick={() => setVisibleCount(n => n + fileBatch)}>
              Show more recordings ({visibleCount} of {scopedFiles.length})
            </button>}
        </div>
      </main>
    </div>}
    {clip && <Editor key={clipId} selection={clip}
      close={() => setClip(undefined)} />}
    {shortcuts && <KeyboardGuide close={() => setShortcuts(false)} />}
    {imports && <ImportDialog first={!library?.model_ready} busy={busy} error={error} submit={importFolder} initialQuery={draft}
      close={() => { setImports(false); setError('') }} />}
    {removing && <Modal title="Remove this folder?" busy={busy} close={() => setRemoving(undefined)}>
      <p>AudioGrep will remove <bdi>{folderName(removing.path)}</bdi> and its search index. The original files stay on your device.</p>
      <footer><button disabled={busy} onClick={() => setRemoving(undefined)}>Cancel</button>
        <button className="danger" disabled={busy} onClick={remove}>Remove folder</button></footer>
    </Modal>}
  </div>
}
