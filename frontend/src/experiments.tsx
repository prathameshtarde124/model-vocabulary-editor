import { useState } from 'react'
import { Activity, CircleCheck, Cpu, Download, Gauge, PackageCheck, Play, ShieldCheck, Sparkles } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Button } from './components/ui/button'
import { Input } from './components/ui/input'
import { Empty, Field, PageTitle, Panel, isActive } from './components/shared'
import { api, bytes, number } from './lib'
import type { Actions, Embedding, Metrics } from './types'

const chartAxis = { fill: 'var(--subtle)', fontSize: 12 }
const tooltipStyle = { background: 'var(--well)', border: '1px solid var(--line)', borderRadius: '8px', color: 'var(--text)' }

export function WeightsPage({ workspace, busy, task, navigate }: Actions) {
  const model = workspace?.model
  const [id, setId] = useState(model?.added[0]?.id.toString() ?? '')
  const [comparison, setComparison] = useState('')
  const [vector, setVector] = useState<Embedding | null>(null)
  const [coordinate, setCoordinate] = useState(0)
  const [newValue, setNewValue] = useState('')

  function updateView(next: Embedding) {
    setVector(next)
    setCoordinate(0)
    setNewValue(next.values[0].toString())
  }
  async function inspect(id: string, reference: string) {
    const result = await task(() => api<Embedding>(`/embeddings/${encodeURIComponent(id)}${reference ? `?compare_id=${encodeURIComponent(reference)}` : ''}`))
    if (result) updateView(result)
  }

  const chart = vector?.values.map((value, index) => ({ index, value }))
  return <>
    <PageTitle title="Weight Editor" description="Inspect embeddings and edit individual coordinates in newly added rows." />
    <Panel title="Select a token" description="Use an existing token ID for inspection or a committed addition for editing.">
      <div className="panel-body">
        <form className="form-row" onSubmit={(event) => { event.preventDefault(); void inspect(id, comparison) }}>
          <Field label="Token ID"><Input type="number" min="0" step="1" value={id} required onChange={(event) => setId(event.target.value)} /></Field>
          <Field label="Compare with ID"><Input type="number" min="0" step="1" placeholder="Original constituent mean" value={comparison} onChange={(event) => setComparison(event.target.value)} /></Field>
          <Button disabled={!model || busy}><Activity size={16} /> Inspect vector</Button>
        </form>
        {model?.added.length ? <div className="chip-line">{model.added.map((item) =>
          <Button key={item.id} variant="secondary" disabled={busy} onClick={() => { setId(String(item.id)); void inspect(String(item.id), comparison) }}>
            {item.term}<span className="muted">#{item.id}</span>
          </Button>)}</div> : <Button variant="secondary" onClick={() => navigate('vocabulary')}>Open Vocabulary Editor</Button>}
      </div>
    </Panel>
    {vector && chart ? <>
      <Panel title={`Embedding · ${vector.token}`} description={`Token #${vector.id} · ${vector.dimensions} dimensions`}
        action={<span className={`badge ${vector.editable ? 'accent-badge' : ''}`}>{vector.editable ? 'Editable addition' : 'Pretrained row'}</span>}>
        <div className="panel-body">
          <dl className="detail-grid">
            <div><dt>Mean</dt><dd>{vector.mean.toPrecision(4)}</dd></div>
            <div><dt>Standard deviation</dt><dd>{vector.std.toPrecision(4)}</dd></div>
            <div><dt>L2 norm</dt><dd>{vector.norm.toPrecision(4)}</dd></div>
            <div><dt>Cosine similarity</dt><dd>{vector.similarity?.toFixed(5) ?? '—'}</dd></div>
            <div><dt>Minimum</dt><dd>{vector.min.toPrecision(4)}</dd></div>
            <div><dt>Maximum</dt><dd>{vector.max.toPrecision(4)}</dd></div>
            <div><dt>{vector.compare_id === null ? 'Original constituent IDs' : 'Comparison ID'}</dt>
              <dd className="mono">{vector.compare_id ?? (vector.original_ids.join(', ') || '—')}</dd></div>
          </dl>
          <div className="chart" aria-label="Embedding coordinate values">
            <ResponsiveContainer width="100%" height="100%" minWidth={0}><LineChart data={chart} margin={{ left: 0, right: 20, top: 8 }}>
              <CartesianGrid stroke="var(--faint-line)" vertical={false} />
              <XAxis dataKey="index" tick={chartAxis} minTickGap={40} stroke="var(--line)" />
              <YAxis tick={chartAxis} stroke="var(--line)" width={52} />
              <Tooltip contentStyle={tooltipStyle} labelFormatter={(value) => `Coordinate ${value}`} />
              <Line type="linear" dataKey="value" dot={false} stroke="var(--accent)" strokeWidth={1.5} isAnimationActive={false} />
            </LineChart></ResponsiveContainer>
          </div>
        </div>
      </Panel>
      {vector.editable && <Panel title="Edit coordinate" description="The input and output embeddings share this weight.">
        <form className="panel-body form-row" onSubmit={async (event) => {
          event.preventDefault()
          const result = await task(() => api<Embedding>(`/embeddings/${vector.id}`, 'PATCH', { index: coordinate, value: Number(newValue) }), 'Embedding updated')
          if (result) {
            const updated = vector.compare_id === null ? result : await task(() => api<Embedding>(`/embeddings/${vector.id}?compare_id=${vector.compare_id}`))
            if (updated) { setVector(updated); setNewValue(updated.values[coordinate].toString()) }
          }
        }}>
          <Field label="Coordinate index"><Input type="number" min={0} max={vector.dimensions - 1} value={coordinate} required
            onChange={(event) => { const index = Number(event.target.value); setCoordinate(index); setNewValue(vector.values[index]?.toString() ?? '') }} /></Field>
          <Field label="New value"><Input type="number" min={-10} max={10} step="any" value={newValue} required onChange={(event) => setNewValue(event.target.value)} /></Field>
          <Button disabled={busy}>Save coordinate</Button>
        </form>
      </Panel>}
    </> : <Panel title="Embedding vector"><Empty icon={Activity} title="No vector selected" detail="Enter a numeric token ID or select a committed token." /></Panel>}
  </>
}

export function TrainingPage({ workspace, navigate, busy, task }: Actions) {
  const [rate, setRate] = useState(0.003)
  const [batch, setBatch] = useState(2)
  const [steps, setSteps] = useState(12)
  const [length, setLength] = useState(48)
  const [device, setDevice] = useState('cpu')
  const report = workspace?.model?.training
  const job = workspace?.job
  const loss = job?.kind === 'training' && isActive(job) ? job.losses : report?.losses ?? []
  const ready = Boolean(workspace?.model?.added.length && workspace?.dataset)

  return <>
    <PageTitle title="Training Studio" description="Optimize only the newly added embedding rows with causal language modeling." />
    <Panel title="Training configuration" description="The optimizer operates on a separate tensor of added rows.">
      <form className="panel-body" onSubmit={(event) => {
        event.preventDefault()
        void task(() => api('/training', 'POST', { learning_rate: rate, batch_size: batch, steps, sequence_length: length, device }))
      }}>
        <div className="form-grid">
          <Field label="Learning rate"><Input type="number" min="0.000001" max="0.1" step="any" value={rate} onChange={(event) => setRate(Number(event.target.value))} required /></Field>
          <Field label="Batch size"><Input type="number" min="1" max="8" value={batch} onChange={(event) => setBatch(Number(event.target.value))} required /></Field>
          <Field label="Training steps"><Input type="number" min="1" max="200" value={steps} onChange={(event) => setSteps(Number(event.target.value))} required /></Field>
          <Field label="Sequence length"><Input type="number" min="8" max="128" value={length} onChange={(event) => setLength(Number(event.target.value))} required /></Field>
          <Field label="Device"><select className="input" value={device} onChange={(event) => setDevice(event.target.value)}>
            <option value="cpu">CPU</option><option value="cuda" disabled={!workspace?.settings.cuda}>CUDA{workspace?.settings.cuda ? '' : ' · unavailable'}</option>
          </select></Field>
        </div>
        <div className="actions">
          <Button disabled={busy || !ready}><Play size={15} /> Start selective training</Button>
          {!ready && <span className="muted">Load a dataset and commit vocabulary additions to train.</span>}
        </div>
      </form>
    </Panel>
    <Panel title="Training loss" description="Causal loss on batches containing vocabulary additions."
      action={report?.original_weights_verified && <span className="badge success"><ShieldCheck size={14} /> Original weights verified</span>}>
      {loss.length ? <div className="panel-body">
        <dl className="detail-grid compact">
          <div><dt>Recorded steps</dt><dd>{loss.length}</dd></div>
          <div><dt>Latest loss</dt><dd>{loss.at(-1)?.toFixed(4)}</dd></div>
          {report && <div><dt>Last completed run</dt><dd>{number(report.seconds, 2)} s</dd></div>}
        </dl>
        <div className="chart" aria-label="Training loss by step">
          <ResponsiveContainer width="100%" height="100%" minWidth={0}><LineChart data={loss.map((value, index) => ({ step: index + 1, loss: value }))} margin={{ left: 0, right: 20, top: 8 }}>
            <CartesianGrid stroke="var(--faint-line)" vertical={false} />
            <XAxis dataKey="step" tick={chartAxis} stroke="var(--line)" allowDecimals={false} />
            <YAxis tick={chartAxis} stroke="var(--line)" domain={['auto', 'auto']} width={52} />
            <Tooltip contentStyle={tooltipStyle} labelFormatter={(value) => `Step ${value}`} />
            <Line dataKey="loss" type="linear" stroke="var(--accent)" strokeWidth={2} dot={loss.length < 32} isAnimationActive={false} />
          </LineChart></ResponsiveContainer>
        </div>
        {report && <Button variant="secondary" onClick={() => navigate('benchmark')}>Open Benchmark Lab</Button>}
      </div> : <Empty icon={Activity} title="Waiting for a training run" detail="Actual loss values appear as the engine completes each step." />}
    </Panel>
  </>
}

const displayMetrics: [string, keyof Omit<Metrics, 'generation_sample'>, (value: number) => string][] = [
  ['Total tokens', 'tokens', number],
  ['Average tokens per sentence', 'tokens_per_sentence', (value) => number(value, 2)],
  ['Vocabulary size', 'vocabulary_size', number],
  ['Safetensors file size', 'model_bytes', bytes],
  ['Median forward latency', 'inference_ms', (value) => `${number(value, 2)} ms`],
  ['Median generation throughput', 'generation_tokens_per_second', (value) => `${number(value, 2)} tok/s`],
  ['Negative log-likelihood per byte', 'nll_per_byte', (value) => number(value, 4)],
  ['Bits per byte', 'bits_per_byte', (value) => number(value, 4)],
]

export function BenchmarkPage({ workspace, busy, task, navigate }: Actions) {
  const [tokens, setTokens] = useState(12)
  const [repetitions, setRepetitions] = useState(3)
  const benchmark = workspace?.benchmark
  return <>
    <PageTitle title="Benchmark Lab" description="Measure both checkpoints on the same held-out text." />
    <Panel title="Benchmark configuration" description="Latency and greedy generation are measured on CPU after a warm-up.">
      <form className="panel-body form-row" onSubmit={(event) => {
        event.preventDefault()
        void task(() => api('/benchmark', 'POST', { generation_tokens: tokens, repetitions }))
      }}>
        <Field label="Generation tokens"><Input type="number" min="4" max="32" value={tokens} onChange={(event) => setTokens(Number(event.target.value))} required /></Field>
        <Field label="Timing repetitions"><Input type="number" min="1" max="8" value={repetitions} onChange={(event) => setRepetitions(Number(event.target.value))} required /></Field>
        <Button disabled={busy || !workspace?.dataset || !workspace?.model?.added.length}><Gauge size={16} /> Run benchmark</Button>
      </form>
    </Panel>
    {benchmark ? <>
      <div className="grid-two">
        <Panel title="Token consumption" description={`${benchmark.evaluation_sentences} held-out sentences · ${number(benchmark.evaluated_bytes)} UTF-8 bytes`}>
          <div className="panel-body">
            <div className="chart chart-short" aria-label="Original and modified token consumption">
              <ResponsiveContainer width="100%" height="100%" minWidth={0}>
                <BarChart data={[{ name: 'Held-out text', Original: benchmark.original.tokens, Modified: benchmark.modified.tokens }]} margin={{ top: 12, right: 12, left: 0 }}>
                  <CartesianGrid stroke="var(--faint-line)" vertical={false} /><XAxis dataKey="name" tick={chartAxis} stroke="var(--line)" />
                  <YAxis tick={chartAxis} stroke="var(--line)" width={48} /><Tooltip contentStyle={tooltipStyle} cursor={false} />
                  <Bar dataKey="Original" fill="var(--chart-original)" radius={[4, 4, 0, 0]} maxBarSize={66} isAnimationActive={false} />
                  <Bar dataKey="Modified" fill="var(--accent)" radius={[4, 4, 0, 0]} maxBarSize={66} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
            <div className="chart-legend"><span><i /> Original</span><span><i /> Modified</span></div>
          </div>
        </Panel>
        <Panel title="Evaluation summary">
          <div className="panel-body">
            <dl className="detail-grid">
              <div><dt>Token reduction</dt><dd>{number(benchmark.token_reduction, 2)}%</dd></div>
              <div><dt>Training duration</dt><dd>{benchmark.training_seconds === null ? '—' : `${number(benchmark.training_seconds, 2)} s`}</dd></div>
              <div><dt>Inference device</dt><dd>{benchmark.device.toUpperCase()}</dd></div>
              <div><dt>Timing repetitions</dt><dd>{benchmark.repetitions}</dd></div>
            </dl>
            <p className="muted">Byte-normalized likelihood scores both tokenizers on the same UTF-8 text. Lower values indicate higher likelihood under this scoring procedure.</p>
            <Button variant="secondary" onClick={() => navigate('export')}>Open Export Model</Button>
          </div>
        </Panel>
      </div>
      <Panel title="Before and after" description="Token count, generation throughput, and quality are measured independently.">
        <div className="table-wrap"><table>
          <thead><tr><th>Metric</th><th>Original</th><th>Modified</th></tr></thead>
          <tbody>{displayMetrics.map(([label, key, format]) => <tr key={key}>
            <td>{label}</td><td>{format(benchmark.original[key])}</td><td>{format(benchmark.modified[key])}</td>
          </tr>)}</tbody>
        </table></div>
      </Panel>
      <Panel title="Generation samples" description={`Greedy generation · ${benchmark.generation_tokens} tokens per model`}>
        <div className="panel-body">
          <p className="muted">Shared prompt</p><blockquote>{benchmark.generation_prompt}</blockquote>
          <div className="grid-two">
            <div><h3>Original</h3><blockquote>{benchmark.original.generation_sample || 'No visible characters generated.'}</blockquote></div>
            <div><h3>Modified</h3><blockquote>{benchmark.modified.generation_sample || 'No visible characters generated.'}</blockquote></div>
          </div>
        </div>
      </Panel>
    </> : <Panel title="Measured results"><Empty icon={Gauge} title="No benchmark yet" detail="Load a dataset and commit vocabulary additions to compare checkpoints." /></Panel>}
  </>
}

export function ExportPage({ workspace, busy, task }: Actions) {
  return <>
    <PageTitle title="Export Model" description="Build a verified, Hugging Face-compatible checkpoint archive." />
    <Panel title="Checkpoint archive" description="Before download, the workspace reloads the checkpoint and verifies that it can run inference.">
      <div className="panel-body">
        <ul className="file-list">{[
          ['Safetensors weights', 'model.safetensors'],
          ['Tokenizer assets', 'tokenizer.json, vocab.json, merges.txt and tokenizer settings'],
          ['Model and generation configuration', 'config.json, generation_config.json'],
          ['Evaluation report', 'benchmark.json'],
          ['Edit history', 'vocabulary-history.json'],
          ['Model card', 'README.md'],
        ].map(([label, name]) => <li key={name}><CircleCheck size={16} /><span><strong>{label}</strong><small>{name}</small></span></li>)}</ul>
        <div className="actions">
          <Button disabled={busy || !workspace?.model?.added.length} onClick={() => task(() => api('/export', 'POST'))}><PackageCheck size={16} /> Build and verify ZIP</Button>
          {workspace?.export && <Button asChild variant="secondary"><a href="/api/export/download"><Download size={16} /> Download ZIP · {bytes(workspace.export.bytes)}</a></Button>}
        </div>
        {workspace?.export && <span className="badge success"><ShieldCheck size={14} /> Reload and inference verified</span>}
      </div>
    </Panel>
  </>
}

export function SettingsPage({ workspace, useGemini, setGemini }: Actions) {
  const config = workspace?.settings
  return <>
    <PageTitle title="Settings" description="Review the workspace runtime and choose how to analyze datasets." />
    <Panel title="Gemini" description="Gemini adds domain, semantic importance, explanation, and priority to eligible terms."
      action={<Sparkles size={18} className="panel-icon" />}>
      <div className="panel-body">
        <label className="checkbox-line"><input type="checkbox" checked={useGemini} onChange={(event) => setGemini(event.target.checked)} /> Use Gemini for dataset analysis</label>
        <dl className="detail-grid">
          <div><dt>Server configuration</dt><dd>{config?.gemini_configured ? 'API key configured' : 'API key unavailable'}</dd></div>
          <div><dt>Gemini model</dt><dd className="mono">{config?.gemini_model ?? '—'}</dd></div>
        </dl>
        <p className="muted">Configure GEMINI_API_KEY and optionally GEMINI_MODEL on the server. When enabled, Gemini receives candidate terms and short excerpts from the training split.</p>
      </div>
    </Panel>
    <Panel title="Engine" action={<Cpu size={18} className="panel-icon" />}>
      <div className="panel-body">
        <dl className="detail-grid">
          <div><dt>Execution devices</dt><dd>{config?.cuda ? 'CPU + CUDA' : 'CPU'}</dd></div>
          <div><dt>PyTorch CPU threads</dt><dd>{config?.torch_threads ?? '—'}</dd></div>
          <div><dt>Upload limit</dt><dd>{config ? bytes(config.upload_limit) : '—'}</dd></div>
          <div><dt>Default checkpoint</dt><dd className="mono">{config?.default_model ?? '—'}</dd></div>
        </dl>
        <p className="muted">Datasets, job state, and edits are held by the running engine. Export your checkpoint before restarting it.</p>
      </div>
    </Panel>
  </>
}
