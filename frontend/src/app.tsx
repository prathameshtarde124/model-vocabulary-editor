import { lazy, Suspense, useCallback, useEffect, useState } from 'react'
import {
  Activity, Boxes, ChevronRight, CodeXml, Database, Download, Gauge, House,
  ListPlus, Menu, ScanText, Settings2, X,
} from 'lucide-react'
import { api, cn } from './lib'
import type { Actions, Job, Page, Workspace } from './types'
import { Button } from './components/ui/button'
import { InlineError, isActive, JobStatus } from './components/shared'
import { Overview } from './overview'
import { DatasetPage, ModelPage, TokenizerPage, VocabularyPage } from './workbench'

const brandMark = new URL('./assets/mve-mark.png', import.meta.url).href

const sections = [
  { label: 'Workspace', links: [
    { id: 'overview', label: 'Overview', icon: House },
    { id: 'models', label: 'Model Explorer', icon: Boxes },
    { id: 'dataset', label: 'Dataset Analyzer', icon: Database },
    { id: 'tokenizer', label: 'Tokenizer Inspector', icon: ScanText },
    { id: 'vocabulary', label: 'Vocabulary Editor', icon: ListPlus },
    { id: 'weights', label: 'Weight Editor', icon: Activity },
  ] },
  { label: 'Experiments', links: [
    { id: 'training', label: 'Training Studio', icon: CodeXml },
    { id: 'benchmark', label: 'Benchmark Lab', icon: Gauge },
    { id: 'export', label: 'Export Model', icon: Download },
  ] },
  { label: 'System', links: [{ id: 'settings', label: 'Settings', icon: Settings2 }] },
] as const

const pages = {
  overview: Overview, models: ModelPage, dataset: DatasetPage, tokenizer: TokenizerPage,
  vocabulary: VocabularyPage,
  weights: lazy(() => import('./experiments').then((module) => ({ default: module.WeightsPage }))),
  training: lazy(() => import('./experiments').then((module) => ({ default: module.TrainingPage }))),
  benchmark: lazy(() => import('./experiments').then((module) => ({ default: module.BenchmarkPage }))),
  export: lazy(() => import('./experiments').then((module) => ({ default: module.ExportPage }))),
  settings: lazy(() => import('./experiments').then((module) => ({ default: module.SettingsPage }))),
}

function currentPage(): Page {
  const candidate = window.location.hash.slice(1)
  return Object.hasOwn(pages, candidate) ? candidate as Page : 'overview'
}

export function App() {
  const [page, setPage] = useState<Page>(currentPage)
  const [workspace, setWorkspace] = useState<Workspace | null>(null)
  const [staged, setStaged] = useState<string[]>([])
  const [submitting, setSubmitting] = useState(false)
  const [problem, setProblem] = useState('')
  const [message, setMessage] = useState('')
  const [menuOpen, setMenuOpen] = useState(false)
  const [useGemini, setUseGemini] = useState(() => localStorage.getItem('mve-gemini') !== 'off')
  const job = workspace?.job
  const active = isActive(job)
  const jobId = job?.id

  const refresh = useCallback(async () => {
    const result = await api<Workspace>('/workspace')
    setWorkspace(result)
    return result
  }, [])

  useEffect(() => {
    refresh().catch((issue: Error) => setProblem(issue.message))
    const handle = () => {
      setPage(currentPage())
      setMenuOpen(false)
      setProblem('')
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', handle)
    return () => window.removeEventListener('hashchange', handle)
  }, [refresh])

  useEffect(() => {
    if (!active || !jobId) return
    let mounted = true
    let timer: number
    const poll = async () => {
      try {
        const current = await api<Job>(`/jobs/${jobId}`)
        if (!mounted) return
        if (isActive(current)) {
          setWorkspace((previous) => previous?.job?.id === current.id ? { ...previous, job: current } : previous)
          timer = window.setTimeout(poll, 550)
        } else {
          await refresh()
        }
      } catch (issue) {
        if (mounted) {
          setProblem((issue as Error).message)
          timer = window.setTimeout(poll, 2000)
        }
      }
    }
    timer = window.setTimeout(poll, 450)
    return () => { mounted = false; window.clearTimeout(timer) }
  }, [active, jobId, refresh])

  useEffect(() => {
    if (!message) return
    const timer = window.setTimeout(() => setMessage(''), 4200)
    return () => window.clearTimeout(timer)
  }, [message])

  const task: Actions['task'] = async (action, success) => {
    setSubmitting(true)
    setProblem('')
    try {
      const result = await action()
      await refresh()
      if (success) setMessage(success)
      return result
    } catch (issue) {
      setProblem((issue as Error).message)
      return null
    } finally {
      setSubmitting(false)
    }
  }

  const navigate = (destination: Page) => {
    window.location.hash = destination === 'overview' ? '' : destination
    setMenuOpen(false)
  }
  const stage = (terms: string[]) => {
    const known = new Set(workspace?.model?.added.map((item) => item.term))
    const next = [...new Set([...staged, ...terms.map((term) => term.trim())])].filter((term) => term && !known.has(term))
    if (next.length > 64 || next.some((term) => term.length > 80 || /[\u0000-\u001f\u007f]/.test(term))) {
      setProblem('Stage up to 64 tokens of 1–80 characters. Control characters are unsupported.')
      return
    }
    setStaged(next)
    setProblem('')
  }

  const actions: Actions = {
    workspace, busy: active || submitting, staged, stage, task, navigate, error: setProblem,
    unstage: (terms) => setStaged((current) => current.filter((term) => !terms.includes(term))),
    useGemini,
    setGemini: (enabled) => { localStorage.setItem('mve-gemini', enabled ? 'on' : 'off'); setUseGemini(enabled) },
  }
  const title = sections.flatMap((group) => [...group.links]).find((link) => link.id === page)?.label
  const View = pages[page]

  return <div className="app-shell">
    {menuOpen && <button className="scrim" aria-label="Close navigation" onClick={() => setMenuOpen(false)} />}
    <aside id="workspace-sidebar" className={cn('sidebar', menuOpen && 'sidebar-open')}>
      <a className="brand" href="#" aria-label="Model Vocabulary Editor overview">
        <img className="brand-icon" src={brandMark} width={48} height={48} alt="" />
        <span><strong>MVE</strong><small>Model Vocabulary Editor</small></span>
      </a>
      <nav aria-label="Workspace navigation">
        {sections.map((section) => <div className="nav-group" key={section.label}>
          <p>{section.label}</p>
          {section.links.map(({ id, label, icon: Icon }) => <a key={id} href={id === 'overview' ? '#' : `#${id}`} aria-current={page === id ? 'page' : undefined}
            className={cn('nav-link', page === id && 'nav-selected')} onClick={() => setMenuOpen(false)}>
            <span className="nav-icon"><Icon size={16} strokeWidth={1.75} /></span><span>{label}</span>{id === 'vocabulary' && staged.length > 0 && <small>{staged.length}</small>}
          </a>)}
        </div>)}
      </nav>
      <div className="sidebar-footer"><span className={cn('status-dot', workspace && 'status-live')} />{workspace ? 'Engine connected' : 'Connecting to engine'}</div>
    </aside>
    <div className="app-content">
      <div className="topbar">
        <div className="breadcrumbs">
          <Button variant="ghost" className="mobile-menu" aria-label="Open navigation" aria-expanded={menuOpen}
            aria-controls="workspace-sidebar" onClick={() => setMenuOpen(true)}><Menu size={20} /></Button>
          <img className="mobile-brand" src={brandMark} width={28} height={28} alt="" />
          <span>Workspace</span><ChevronRight size={14} /><strong>{title}</strong>
        </div>
        <span className={cn('runtime', workspace?.model && 'runtime-active')}><span className="runtime-icon" /><span>{workspace?.model?.id.split('/').pop() ?? 'No model loaded'}</span></span>
      </div>
      <main className="content">
        {problem && <div className="global-error"><InlineError>{problem}</InlineError><Button variant="ghost" aria-label="Dismiss error" onClick={() => setProblem('')}><X size={16} /></Button></div>}
        {job && (active || job.status === 'failed' || job.status === 'cancelled') && <JobStatus job={job} task={task} />}
        <Suspense fallback={<p className="muted" role="status">Loading workspace view…</p>}>
          <View {...actions} />
        </Suspense>
      </main>
      {message && <div className="toast" role="status">{message}</div>}
    </div>
  </div>
}
