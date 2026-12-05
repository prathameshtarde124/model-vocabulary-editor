import { lazy, Suspense, useCallback, useEffect, useState } from 'react'
import { Gauge, House, ListPlus, LogIn, LogOut, ScanText, Settings2, X } from 'lucide-react'
import { ApiError, api, cn } from './lib'
import type { Actions, AuthStatus, Job, Page, Workspace } from './types'
import { BrandLink } from './components/brand'
import { Button } from './components/ui/button'
import { InlineError, isActive, JobStatus } from './components/shared'
import { Overview } from './overview'
import { LoginPage } from './login'
import { DatasetPage, ModelPage, TokenizerPage, VocabularyPage } from './workbench'

const navigation = [
  { label: 'Overview', icon: House, links: [{ id: 'overview', label: 'Overview' }] },
  { label: 'Explore', icon: ScanText, links: [
    { id: 'models', label: 'Model Explorer' },
    { id: 'dataset', label: 'Dataset Analyzer' },
    { id: 'tokenizer', label: 'Tokenizer Inspector' },
  ] },
  { label: 'Edit', icon: ListPlus, links: [
    { id: 'vocabulary', label: 'Vocabulary Editor' },
    { id: 'weights', label: 'Weight Editor' },
    { id: 'training', label: 'Training Studio' },
  ] },
  { label: 'Evaluate', icon: Gauge, links: [
    { id: 'benchmark', label: 'Benchmark Lab' },
    { id: 'export', label: 'Export Model' },
  ] },
  { label: 'Settings', icon: Settings2, links: [{ id: 'settings', label: 'Settings' }] },
] as const

const pageHref = (page: Page) => page === 'overview' ? '#' : `#${page}`

const pages = {
  overview: Overview, models: ModelPage, dataset: DatasetPage, tokenizer: TokenizerPage,
  vocabulary: VocabularyPage,
  weights: lazy(() => import('./experiments').then((module) => ({ default: module.WeightsPage }))),
  training: lazy(() => import('./experiments').then((module) => ({ default: module.TrainingPage }))),
  benchmark: lazy(() => import('./experiments').then((module) => ({ default: module.BenchmarkPage }))),
  export: lazy(() => import('./experiments').then((module) => ({ default: module.ExportPage }))),
  settings: lazy(() => import('./experiments').then((module) => ({ default: module.SettingsPage }))),
}

function currentPage(): Page | 'login' {
  if (window.location.pathname === '/login') return 'login'
  const candidate = window.location.hash.slice(1)
  return Object.hasOwn(pages, candidate) ? candidate as Page : 'overview'
}

export function App() {
  const [page, setPage] = useState(currentPage)
  const [auth, setAuth] = useState<AuthStatus | null>(null)
  const [authError, setAuthError] = useState('')
  const [workspace, setWorkspace] = useState<Workspace | null>(null)
  const [staged, setStaged] = useState<string[]>([])
  const [submitting, setSubmitting] = useState(false)
  const [problem, setProblem] = useState('')
  const [message, setMessage] = useState('')
  const [useGemini, setUseGemini] = useState(() => localStorage.getItem('mve-gemini') !== 'off')
  const job = workspace?.job
  const active = isActive(job)
  const jobId = job?.id

  const refresh = useCallback(async () => {
    const result = await api<Workspace>('/workspace')
    setWorkspace(result)
    return result
  }, [])

  const reportError = useCallback((issue: unknown) => {
    if (issue instanceof ApiError && issue.status === 401) {
      setAuth((previous) => previous ? { ...previous, user: null } : previous)
      setWorkspace(null)
      return
    }
    setProblem(issue instanceof Error ? issue.message : 'The workspace request failed.')
  }, [])

  const loadAuth = useCallback(async () => {
    setAuthError('')
    try {
      const result = await api<AuthStatus>('/auth/status')
      setAuth(result)
      if (currentPage() !== 'login' && (!result.required || result.user)) {
        await refresh().catch(reportError)
      }
    } catch (issue) {
      setAuthError(issue instanceof Error ? issue.message : 'Could not connect to sign-in.')
    }
  }, [refresh, reportError])

  useEffect(() => {
    void loadAuth()
    const handle = () => {
      setPage(currentPage())
      setProblem('')
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', handle)
    return () => window.removeEventListener('hashchange', handle)
  }, [loadAuth])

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
          reportError(issue)
          timer = window.setTimeout(poll, 2000)
        }
      }
    }
    timer = window.setTimeout(poll, 450)
    return () => { mounted = false; window.clearTimeout(timer) }
  }, [active, jobId, refresh, reportError])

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
      reportError(issue)
      return null
    } finally {
      setSubmitting(false)
    }
  }

  const navigate = (destination: Page) => {
    window.location.hash = pageHref(destination)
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
  const signOut = async () => {
    setSubmitting(true)
    try {
      await api('/auth/logout', 'POST')
      window.location.assign('/login')
    } catch (issue) {
      reportError(issue)
      setSubmitting(false)
    }
  }

  if (page === 'login' || authError || (auth?.required && !auth.user)) {
    return <LoginPage auth={auth} error={authError} retry={loadAuth} />
  }
  if (!auth) return <div className="app-loading" role="status">Opening workspace…</div>

  const group = navigation.find((section) => section.links.some((link) => link.id === page))
  const View = pages[page]

  return <div className="app-shell">
    <header className="workspace-header">
      <div className="header-main">
        <BrandLink href="#" />
        <nav className="primary-nav" aria-label="Workspace navigation">
          {navigation.map((section) => {
            const Icon = section.icon
            return <a key={section.label} href={pageHref(section.links[0].id)}
              className={cn('nav-tab', group === section && 'nav-tab-active')}
              aria-current={group === section ? section.links.length === 1 ? 'page' : 'true' : undefined}>
              <Icon size={15} strokeWidth={1.8} /><span>{section.label}</span>
            </a>
          })}
        </nav>
        <div className="header-actions">
          <span className={cn('runtime', workspace?.model && 'runtime-active')}>
            <span className="runtime-icon" /><span>{workspace?.model?.id.split('/').pop() ?? 'No model loaded'}</span>
          </span>
          {auth.user ? <>
            <span className="account-name" title={auth.user.email}>{auth.user.name || auth.user.email}</span>
            <Button variant="secondary" onClick={signOut} disabled={submitting}><LogOut size={15} /> Sign out</Button>
          </> : <Button asChild variant="secondary"><a href="/login"><LogIn size={15} /> Sign in</a></Button>}
        </div>
      </div>
      {group && group.links.length > 1 && <nav className="secondary-nav" aria-label={`${group.label} pages`}>
        {group.links.map(({ id, label }) => <a key={id} href={pageHref(id)}
          aria-current={page === id ? 'page' : undefined}>
          {label}{id === 'vocabulary' && staged.length > 0 && <span className="staged-count">{staged.length}</span>}
        </a>)}
      </nav>}
    </header>
    <main className="content">
      {problem && <div className="global-error"><InlineError>{problem}</InlineError><Button variant="ghost" aria-label="Dismiss error" onClick={() => setProblem('')}><X size={16} /></Button></div>}
      {job && (active || job.status === 'failed' || job.status === 'cancelled') && <JobStatus job={job} task={task} />}
      <Suspense fallback={<p className="muted" role="status">Loading workspace view…</p>}>
        <View {...actions} />
      </Suspense>
    </main>
    {message && <div className="toast" role="status">{message}</div>}
  </div>
}
