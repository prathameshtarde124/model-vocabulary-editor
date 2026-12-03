import {
  Activity, Boxes, ChevronRight, Database, Gauge, Layers3, ListPlus, ScanText, Play, CircleCheck, Download, CodeXml,
} from 'lucide-react'
import { Button } from './components/ui/button'
import { Empty, PageTitle, Panel } from './components/shared'
import { api, number } from './lib'
import type { Actions, Page } from './types'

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
    { id: 'tokenizer', label: 'Inspect tokenization', detail: 'Compare fragmentation and preview additions', icon: ScanText, done: Boolean(model?.added.length) },
    { id: 'training', label: 'Train added embeddings', detail: 'Update new rows and verify pretrained weights', icon: CodeXml, done: Boolean(model?.training) },
    { id: 'benchmark', label: 'Benchmark the model', detail: 'Measure token use, quality, and generation', icon: Gauge, done: Boolean(bench) },
    { id: 'export', label: 'Export the checkpoint', detail: 'Download a verified Hugging Face archive', icon: Download, done: Boolean(workspace?.export) },
  ] as const
  return <>
    <PageTitle title="Overview" description="Your workspace for tokenizer and embedding engineering." />
    <section className="hero">
      <div className="hero-content">
        <div className="hero-label"><Layers3 size={15} /> Model Vocabulary Editor</div>
        <h2>Engineer your model’s <em>vocabulary.</em></h2>
        <p>Don't just fine-tune your AI model. Engineer its vocabulary.</p>
        <div className="hero-actions">
          <Button onClick={startDemo} disabled={busy || !workspace}><Play size={15} fill="currentColor" /> Start demo</Button>
          <Button variant="secondary" onClick={() => navigate('models')}><Boxes size={16} /> Import model</Button>
        </div>
      </div>
      <div className="hero-visual" aria-hidden="true">
        <div className="visual-grid" />
        <div className="visual-orbit orbit-outer" /><div className="visual-orbit orbit-inner" />
        <div className="visual-card visual-weights">
          <div className="visual-card-label"><Activity size={13} /> EMBEDDINGS</div>
          <div className="visual-barcode">{Array.from({ length: 29 }, (_, index) =>
            <i key={index} style={{ height: `${12 + [9, 21, 3, 15, 26, 10, 18, 5][(index * 7) % 8]}px`, opacity: [0.4, 0.8, 0.26, 0.65, 1][index % 5] }} />
          )}</div>
        </div>
        <div className="visual-card visual-tokens">
          <div className="visual-card-label"><ScanText size={13} /> TOKENIZATION</div>
          <div className="visual-chips"><span>micro</span><span>seg</span><span>mentation</span></div>
        </div>
        <span className="visual-spark spark-one" /><span className="visual-spark spark-two" /><span className="visual-spark spark-three" />
      </div>
    </section>
    <div className="stat-grid" aria-label="Workspace metrics">
      {stats.map(({ label, icon: Icon, value, detail }) => <article className="stat" key={label}>
        <div className="stat-label"><Icon size={17} />{label}</div>
        <strong>{value}</strong><small>{detail}</small>
      </article>)}
    </div>
    <div className="overview-columns">
      <Panel title="Experiment workflow" description="From a base checkpoint to a verified export.">
        <div className="workflow">
          {workflow.map(({ label, detail, id, icon: Icon, done }) => <button key={id} type="button" onClick={() => navigate(id as Page)}>
            <span className={`workflow-icon ${done ? 'is-done' : ''}`}>{done ? <CircleCheck size={16} /> : <Icon size={16} />}</span>
            <span><strong>{label}</strong><small>{detail}</small></span><ChevronRight className="workflow-next" size={15} />
          </button>)}
        </div>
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
