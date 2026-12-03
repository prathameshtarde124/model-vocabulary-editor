import type { ReactNode } from 'react'
import type { LucideIcon } from 'lucide-react'
import { AlertCircle, LoaderCircle } from 'lucide-react'
import { Button } from './ui/button'
import { api, cn } from '../lib'
import type { Actions, Job, JobKind } from '../types'

export const jobLabels: Record<JobKind, string> = {
  import: 'Model import', analyze: 'Dataset analysis', training: 'Selective training',
  benchmark: 'Benchmark', export: 'Model export',
}

export function PageTitle({ title, description, children }: { title: string; description: string; children?: ReactNode }) {
  return <header className="page-title">
    <div><h1>{title}</h1><p>{description}</p></div>
    {children && <div className="page-actions">{children}</div>}
  </header>
}

export function Panel({ title, description, children, action, className }: {
  title: string; description?: string; children: ReactNode; action?: ReactNode; className?: string
}) {
  return <section className={cn('panel', className)}>
    <div className="panel-heading">
      <div><h2>{title}</h2>{description && <p>{description}</p>}</div>
      {action}
    </div>
    {children}
  </section>
}

export function Field({ label, children, help }: { label: string; children: ReactNode; help?: string }) {
  return <label className="field"><span>{label}</span>{children}{help && <small>{help}</small>}</label>
}

export function Empty({ icon: Icon, title, detail, children }: {
  icon: LucideIcon; title: string; detail?: string; children?: ReactNode
}) {
  return <div className="empty">
    <div className="empty-icon"><Icon size={19} /></div>
    <strong>{title}</strong>{detail && <p>{detail}</p>}{children}
  </div>
}

export function InlineError({ children }: { children: ReactNode }) {
  return <div className="notice notice-error" role="alert"><AlertCircle size={16} />{children}</div>
}

export function isActive(job?: Job | null) { return job?.status === 'running' || job?.status === 'queued' }

export function JobStatus({ job, task }: { job: Job; task: Actions['task'] }) {
  const active = isActive(job)
  const percent = job.total ? Math.min(100, Math.round(job.completed * 100 / job.total)) : 0
  return <div className="job" role="status">
    <div className="job-line">
      <span>{active && <LoaderCircle size={15} className="spin" />}<strong>{jobLabels[job.kind]}</strong><small>{job.message}</small></span>
      {active && job.message !== 'Cancellation requested' && <Button variant="ghost" onClick={() => task(() => api(`/jobs/${job.id}/cancel`, 'POST'))}>Cancel</Button>}
    </div>
    {active && job.total > 0 && <progress max="100" value={percent} aria-label={jobLabels[job.kind]} />}
    {job.error && <InlineError>{job.error}</InlineError>}
  </div>
}
