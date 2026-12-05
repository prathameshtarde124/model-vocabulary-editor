import { useId, useState } from 'react'
import {
  Activity, ArrowDown, ArrowRight, Boxes, ChevronRight, Database, Gauge, Layers3, ListPlus, ScanText,
  Play, CircleCheck, Download, CodeXml,
} from 'lucide-react'
import { AssemblyLogo, LogoGuide } from './components/brand'
import { Button } from './components/ui/button'
import { Empty, Panel } from './components/shared'
import { api, number } from './lib'
import type { Actions } from './types'

// These are the actual DistilGPT2 tokens for each term in isolation.
const examples = [
  { term: 'observability', original: ['ob', 'serv', 'ability'] },
  { term: 'microservices', original: ['micro', 'services'] },
  { term: 'vectorization', original: ['vector', 'ization'] },
]

function TokenExample() {
  const [example, setExample] = useState(examples[0])
  const titleId = useId()
  const diagramId = useId()
  const savings = example.original.length - 1

  return <section className="token-example" aria-labelledby={titleId}>
    <div className="example-heading">
      <h2 id={titleId}>Token comparison</h2>
      <span>DistilGPT2 example</span>
    </div>
    <div className="example-terms" role="group" aria-label="Example terms">
      {examples.map((item) => <button key={item.term} type="button" aria-pressed={item === example}
        aria-controls={diagramId} onClick={() => setExample(item)}>{item.term}</button>)}
    </div>
    <div className="example-diagram" id={diagramId} aria-live="polite">
      <div className="example-row">
        <div className="example-label"><span>Original</span><span>{example.original.length} tokens</span></div>
        <ol className="example-pieces" aria-label="Original tokens">
          {example.original.map((part) => <li key={part}><code>{part}</code></li>)}
        </ol>
      </div>
      <div className="example-connector" aria-hidden="true"><span><ArrowDown size={14} /></span></div>
      <div className="example-row">
        <div className="example-label"><span>With added term</span><span>1 token</span></div>
        <div className="example-token"><code>{example.term}</code></div>
      </div>
      <div className="example-result"><span>{savings} fewer {savings === 1 ? 'token' : 'tokens'}</span><span>Term in isolation</span></div>
    </div>
  </section>
}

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
    <section className="hero" aria-labelledby="hero-title">
      <div className="hero-mark"><AssemblyLogo /></div>
      <div className="hero-content">
        <span className="hero-label">GPT-2 vocabulary workbench</span>
        <h1 id="hero-title">Teach your model <em>your words.</em></h1>
        <p>Give domain terms their own tokens. Train the new embeddings and measure what changes.</p>
        <div className="hero-actions">
          <Button onClick={startDemo} disabled={busy || !workspace}><Play size={15} fill="currentColor" /> Start demo</Button>
          <Button variant="secondary" onClick={() => navigate('models')}>Import model <ArrowRight size={16} /></Button>
        </div>
      </div>
      <div className="hero-workbench"><TokenExample /></div>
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
            <button type="button" onClick={() => navigate(id)}>
              <span className={`workflow-icon ${done ? 'is-done' : ''}`}>{done ? <CircleCheck size={16} aria-label="Completed" /> : <Icon size={16} />}</span>
              <span><strong>{label}</strong><small>{detail}</small></span><ChevronRight className="workflow-next" size={15} />
            </button>
          </li>)}
        </ol>
      </Panel>
      <div className="stack">
        <Panel title="Inside the workflow" className="overview-guide">
          <LogoGuide navigate={navigate} workspace={workspace} />
        </Panel>
        <div className="grid-two overview-results">
          <Panel title="Training status">
            {model?.training
              ? <div className="summary-block"><span className="badge success"><CircleCheck size={13} /> Original weights verified</span><strong>{model.training.steps} steps completed</strong><small>{number(model.training.seconds, 2)} seconds on {model.training.device.toUpperCase()}</small><Button variant="secondary" onClick={() => navigate('training')}>View training</Button></div>
              : <Empty icon={Activity} title="No completed training run" detail="Commit new tokens to train their embedding rows." />}
          </Panel>
          <Panel title="Benchmark results">
            {bench
              ? <div className="summary-block"><strong>{number(bench.original.tokens)} → {number(bench.modified.tokens)} tokens</strong><small>Across {bench.evaluation_sentences} held-out sentences</small><Button variant="secondary" onClick={() => navigate('benchmark')}>View benchmark</Button></div>
              : <Empty icon={Gauge} title="No benchmark results" detail="Measure both models on the same held-out text." />}
          </Panel>
        </div>
      </div>
    </div>
  </>
}
