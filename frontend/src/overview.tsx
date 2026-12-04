import {
  Activity, Boxes, ChevronRight, Database, Gauge, Layers3, ListPlus, ScanText, Play, CircleCheck, Download, CodeXml,
} from 'lucide-react'
import { Button } from './components/ui/button'
import { Empty, PageTitle, Panel } from './components/shared'
import { api, number } from './lib'
import type { Actions, Page } from './types'

const logo = '/assets/mve-logo.svg'

export function Overview({ workspace, navigate, task, busy }: Actions) {
  const model = workspace?.model
  const bench = workspace?.benchmark
  const startDemo = async () => {
    const started = await task(() => api('/demo/start', 'POST'))
    if (started) navigate('dataset')
  }
  const stats = [
    { label: 'Active model', icon: Boxes, value: model?.id.split('/').pop() || '—', detail: model?.architecture || 'Import a Hugging Face checkpoint' },
    { label: 'Vocabulary size', icon: Layers3, value: model ? number(model.current_vocabulary_size) : '—', detail: model ? `${number(model.vocabulary_size)} original IDs preserved` : 'Base and added token IDs' },
    { label: 'Added tokens', icon: ListPlus, value: model ? number(model.added.length) : '—', detail: model ? 'Committed vocabulary additions' : 'Tracked as you edit vocabulary' },
    { label: 'Token efficiency', icon: Gauge, value: bench ? `${number(bench.token_reduction, 2)}%` : '—', detail: bench ? 'Token reduction on held-out text' : 'Run a benchmark to measure savings' },
  ]
  const workflow = [
    { id: 'models', label: 'Import a model', detail: 'Load a GPT-2 checkpoint from Hugging Face', icon: Boxes, done: Boolean(model) },
    { id: 'dataset', label: 'Analyze a dataset', detail: 'Find domain terms with Gemini and tokenizer statistics', icon: Database, done: Boolean(workspace?.analysis || model?.added.length) },
    { id: 'tokenizer', label: 'Inspect tokenization', detail: 'Compare fragmentation and preview additions', icon: ScanText, done: false },
    { id: 'vocabulary', label: 'Extend the vocabulary', detail: 'Commit selected terms as new embedding rows', icon: ListPlus, done: Boolean(model?.added.length) },
    { id: 'training', label: 'Train added embeddings', detail: 'Update new rows and verify pretrained weights', icon: CodeXml, done: Boolean(model?.training) },
    { id: 'benchmark', label: 'Benchmark the model', detail: 'Measure token use, quality, and generation', icon: Gauge, done: Boolean(bench) },
    { id: 'export', label: 'Export the checkpoint', detail: 'Download a verified Hugging Face archive', icon: Download, done: Boolean(workspace?.export) },
  ] as const
  return <>
    <PageTitle title="Overview" description="Edit tokenizers, vocabulary, and embeddings." />
    <section className="hero">
      <div className="hero-content">
        <h2>Engineer your model’s <em>vocabulary.</em></h2>
        <p>Don't just fine-tune your AI model. Engineer its vocabulary.</p>
        <div className="hero-actions">
          <Button onClick={startDemo} disabled={busy || !workspace}><Play size={15} fill="currentColor" /> Start demo</Button>
          <Button variant="secondary" onClick={() => navigate('models')}><Boxes size={16} /> Import model</Button>
        </div>
      </div>
      <div className="hero-visual" aria-hidden="true">
        <div className="hero-logo-plate">
          <img src={logo} alt="" width={768} height={332} fetchPriority="high" />
        </div>
      </div>
    </section>
    <dl className="stat-grid" aria-label="Workspace metrics">
      {stats.map(({ label, icon: Icon, value, detail }) => <div className="stat" key={label}>
        <dt className="stat-label"><Icon size={16} />{label}</dt>
        <dd className="stat-display"><strong>{value}</strong><small>{detail}</small></dd>
      </div>)}
    </dl>
    <div className="overview-columns">
      <Panel title="Editing workflow">
        <ol className="workflow">
          {workflow.map(({ label, detail, id, icon: Icon, done }) => <li key={id}>
            <button type="button" onClick={() => navigate(id as Page)}>
              <span className={`workflow-icon ${done ? 'is-done' : ''}`}>{done ? <CircleCheck size={16} aria-label="Completed" /> : <Icon size={16} />}</span>
              <span><strong>{label}</strong><small>{detail}</small></span><ChevronRight className="workflow-next" size={15} />
            </button>
          </li>)}
        </ol>
      </Panel>
      <div className="stack">
        <Panel title="Training status" action={<Activity size={17} className="panel-icon" />}>
          {model?.training
            ? <div className="summary-block"><span className="badge success"><CircleCheck size={13} /> Original weights verified</span><strong>{model.training.steps} steps completed</strong><small>{number(model.training.seconds, 2)} seconds on {model.training.device.toUpperCase()}</small><Button variant="secondary" onClick={() => navigate('training')}>View training</Button></div>
            : <Empty icon={Activity} title="No completed training run" detail="Commit new tokens to train their embedding rows." />}
        </Panel>
        <Panel title="Benchmark results" action={<Gauge size={17} className="panel-icon" />}>
          {bench
            ? <div className="summary-block"><strong>{number(bench.original.tokens)} → {number(bench.modified.tokens)} tokens</strong><small>Across {bench.evaluation_sentences} held-out sentences</small><Button variant="secondary" onClick={() => navigate('benchmark')}>View benchmark</Button></div>
            : <Empty icon={Gauge} title="No benchmark results" detail="Measure both models on the same held-out text." />}
        </Panel>
      </div>
    </div>
  </>
}
