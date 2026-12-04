import { useEffect, useRef, useState } from 'react'
import {
  Boxes, CircleCheck, Cpu, Database, FileText, Layers3, ListPlus, Plus, ScanText, Sparkles, Upload, X,
} from 'lucide-react'
import { Button } from './components/ui/button'
import { Input } from './components/ui/input'
import { Empty, Field, PageTitle, Panel } from './components/shared'
import { api, bytes, cn, number } from './lib'
import type { Actions, Inspection, TokenGroup } from './types'

export function ModelPage({ workspace, busy, task, navigate }: Actions) {
  const model = workspace?.model
  const defaultId = workspace?.settings.default_model || 'distilbert/distilgpt2'
  const [id, setId] = useState(model?.id ?? defaultId)
  const presets = [
    { id: defaultId, label: 'DistilGPT2', icon: Boxes, detail: 'Pretrained model for the complete vocabulary and training demo.' },
    { id: 'hf-internal-testing/tiny-random-gpt2', label: 'Tiny GPT-2', icon: Cpu, detail: 'Small, random-weight checkpoint for testing imports and tokenization.' },
  ]

  return <>
    <PageTitle title="Model Explorer" description="Import and validate a GPT-2 compatible Hugging Face checkpoint." />
    <div className="model-presets" role="group" aria-label="Model choices">
      {presets.map(({ id: preset, label, icon: Icon, detail }) => <button
        className={cn('model-preset', id === preset && 'model-preset-selected')}
        key={preset} type="button" aria-pressed={id === preset} disabled={busy}
        onClick={() => setId(preset)}
      >
        <span className="model-preset-icon"><Icon size={20} /></span>
        <strong>{label}</strong>
        <span className="mono">{preset}</span>
        <span className="muted">{detail}</span>
      </button>)}
    </div>
    <Panel title="Import from Hugging Face" description="The engine caches downloaded Safetensors and preserves the base model.">
      <form className="panel-body form-row" onSubmit={(event) => {
        event.preventDefault()
        if (model?.added.length && !window.confirm('Importing a checkpoint replaces the current model and its committed edits. Continue?')) return
        void task(() => api('/model/import', 'POST', { model_id: id.trim() }))
      }}>
        <Field label="Model ID"><Input value={id} onChange={(event) => setId(event.target.value)} placeholder={defaultId} required /></Field>
        <Button disabled={busy || !id.trim()}><Boxes size={16} /> Import checkpoint</Button>
      </form>
    </Panel>
    <Panel title="Active checkpoint" action={model && <span className="badge success"><CircleCheck size={13} /> Compatible</span>}>
      {model ? <div className="panel-body">
        <h3 className="mono">{model.id}</h3>
        <dl className="detail-grid">
          <div><dt>Architecture</dt><dd>{model.architecture}</dd></div>
          <div><dt>Parameters</dt><dd>{number(model.parameters)}</dd></div>
          <div><dt>Base vocabulary</dt><dd>{number(model.vocabulary_size)}</dd></div>
          <div><dt>Embedding dimensions</dt><dd>{number(model.embedding_dimensions)}</dd></div>
          <div><dt>Context length</dt><dd>{number(model.context_length)}</dd></div>
          <div><dt>Checkpoint size</dt><dd>{bytes(model.model_bytes)}</dd></div>
          <div><dt>Embedding weights</dt><dd>Tied input and output</dd></div>
          <div><dt>Revision</dt><dd className="mono" title={model.revision ?? ''}>{model.revision?.slice(0, 12) || 'Local'}</dd></div>
        </dl>
        <div className="chip-line">{Object.entries(model.special_tokens).map(([kind, token]) => <span className="chip" key={kind}>{kind} · {token}</span>)}</div>
        <Button variant="secondary" onClick={() => navigate('dataset')}>Open Dataset Analyzer</Button>
      </div> : <Empty icon={Boxes} title="No checkpoint loaded" detail="Import DistilGPT2 or enter another compatible model ID." />}
    </Panel>
  </>
}

export function DatasetPage({ workspace, busy, task, stage, unstage, staged, useGemini, setGemini, navigate }: Actions) {
  const upload = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const dataset = workspace?.dataset
  const analysis = workspace?.analysis
  const uploadFile = (file?: File) => {
    if (!file || busy) return
    const form = new FormData()
    form.append('file', file)
    return task(() => api('/dataset/upload', 'POST', form), 'Dataset loaded')
  }
  return <>
    <PageTitle title="Dataset Analyzer" description="Find high-value vocabulary in a domain corpus." />
    <div className="grid-two">
      <Panel title="Load a dataset" description="UTF-8 · TXT, CSV, JSON, JSONL · up to 2 MiB">
        <div className="panel-body">
          <input ref={upload} type="file" accept=".txt,.csv,.json,.jsonl" className="sr-only" tabIndex={-1} aria-label="Upload dataset"
            onChange={(event) => { void uploadFile(event.target.files?.[0]); event.target.value = '' }} />
          <button type="button" className={cn('dropzone', dragging && 'dropzone-active')} disabled={busy}
            onClick={() => upload.current?.click()}
            onDragOver={(event) => { event.preventDefault(); setDragging(true) }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => { event.preventDefault(); setDragging(false); void uploadFile(event.dataTransfer.files[0]) }}>
            <Upload size={22} /><strong>Choose a file or drop it here</strong>
          </button>
          <Button variant="secondary" disabled={busy} onClick={() => task(() => api('/dataset/demo', 'POST'), 'Cybersecurity demo loaded')}>
            <Database size={16} /> Load cybersecurity demo
          </Button>
        </div>
      </Panel>
      <Panel title="Corpus summary">
        {dataset ? <div className="panel-body">
          <h3 className="file-label"><FileText size={17} /> {dataset.name} <small>{bytes(dataset.bytes)}</small></h3>
          <dl className="detail-grid compact">
            <div><dt>Records</dt><dd>{number(dataset.records)}</dd></div>
            <div><dt>Training split</dt><dd>{number(dataset.training_records)}</dd></div>
            <div><dt>Held-out split</dt><dd>{number(dataset.evaluation_records)}</dd></div>
          </dl>
          <details><summary>Sample training records</summary><ul>{dataset.sample.map((text) => <li key={text}>{text}</li>)}</ul></details>
        </div> : <Empty icon={Database} title="No dataset loaded" detail="The engine creates a fixed held-out split from distinct text records." />}
      </Panel>
    </div>
    <Panel title="Vocabulary recommendations" description={analysis ? `Measured on ${analysis.analyzed_records} training records · ${number(analysis.analyzed_tokens)} tokens` : 'Rank exact terms by frequency, fragmentation, and measured savings.'}
      action={<Button disabled={busy || !dataset || !workspace?.model} onClick={() => task(() => api('/dataset/analyze', 'POST', { use_gemini: useGemini }))}>
        <Sparkles size={16} /> Analyze dataset
      </Button>}>
      <div className="panel-body">
        <label className="checkbox-line"><input type="checkbox" checked={useGemini} onChange={(event) => setGemini(event.target.checked)} /> Use Gemini to rank domain terms</label>
        {useGemini && <p className="muted">{workspace?.settings.gemini_configured ? 'Gemini receives candidate terms and excerpts from the training split.' : 'Gemini is not configured on the server. Analysis uses local tokenizer statistics.'}</p>}
        {analysis?.warning && <div className="notice">{analysis.warning}</div>}
        {analysis?.recommendations.length ? <>
          <div className="recommendation-tools">
            <span className="badge">{analysis.source === 'gemini' ? 'Gemini + tokenizer statistics' : 'Local tokenizer statistics'}</span>
            <Button variant="secondary" onClick={() => stage(analysis.recommendations.slice(0, 8).map((row) => row.token))}><Plus size={15} /> Stage top 8</Button>
            <Button variant="secondary" onClick={() => navigate('tokenizer')}>Preview in Tokenizer Inspector</Button>
          </div>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Term</th><th>Frequency</th><th>Base pieces</th><th>Tokens saved</th><th>Priority</th><th>Details</th></tr></thead>
              <tbody>{analysis.recommendations.map((row) => <tr key={row.token}>
                <td><label className="checkbox-line mono"><input type="checkbox" checked={staged.includes(row.token)}
                  onChange={(event) => event.target.checked ? stage([row.token]) : unstage([row.token])} />{row.token}</label></td>
                <td>{number(row.frequency)}</td><td>{row.original_tokens}</td><td className="positive">{number(row.potential_savings)}</td>
                <td><span className={cn('badge', row.priority === 'high' && 'accent-badge')}>{row.priority}</span></td>
                <td><details><summary>{row.source === 'gemini' ? row.domain : 'Tokenizer evidence'}</summary><p>{row.explanation}</p>{row.semantic_importance && <small>Semantic importance · {row.semantic_importance}</small>}</details></td>
              </tr>)}</tbody>
            </table>
          </div>
        </> : <Empty icon={Sparkles} title={analysis ? 'No repeated terms with positive savings' : 'No recommendations yet'}
          detail={analysis ? 'Try a larger corpus or stage exact vocabulary terms manually.' : 'Load a compatible model and a dataset to start analysis.'} />}
      </div>
    </Panel>
  </>
}

function TokenStrip({ group, id }: { group: TokenGroup; id: string }) {
  return <div className="token-strip" aria-label={id}>
    {group.tokens.map((token, index) =>
      <span key={index} className={cn('token-box', token.added && 'token-added')}
        title={`Token ${token.id}, characters ${token.start}–${token.end}`}>
        <code>{token.piece.replaceAll('Ġ', '␠').replaceAll('Ċ', '↵')}</code><small>{token.id}</small>
      </span>
    )}
  </div>
}

const defaultText = 'Microsegmentation and ransomware defense reduce risk. Cryptojacking alerts complement detection of credential stuffing and polymorphic malware.'

export function TokenizerPage({ workspace, staged, stage, busy, navigate }: Actions) {
  const [text, setText] = useState(defaultText)
  const [result, setResult] = useState<Inspection | null>(null)
  const [previewError, setPreviewError] = useState('')
  const [loading, setLoading] = useState(false)
  const modelId = workspace?.model?.id
  const vocabSize = workspace?.model?.current_vocabulary_size
  useEffect(() => {
    if (!modelId || !text.trim()) {
      setResult(null)
      setLoading(false)
      setPreviewError('')
      return
    }
    let current = true
    setLoading(true)
    setPreviewError('')
    const timer = window.setTimeout(async () => {
      try {
        const response = await api<Inspection>('/tokenizer/inspect', 'POST', { text, staged })
        if (current) setResult(response)
      } catch (issue) {
        if (current) { setResult(null); setPreviewError((issue as Error).message) }
      } finally {
        if (current) setLoading(false)
      }
    }, 220)
    return () => { current = false; window.clearTimeout(timer) }
  }, [text, staged, modelId, vocabSize])

  return <>
    <PageTitle title="Tokenizer Inspector" description="Compare the base tokenizer with committed and staged vocabulary."
      ><Button variant="secondary" onClick={() => navigate('vocabulary')}><ListPlus size={16} /> Open Vocabulary Editor</Button></PageTitle>
    <Panel title="Input text" action={<span className="muted mono">{number(text.length)} / 4,000</span>}>
      <div className="panel-body"><textarea className="input textarea" aria-label="Input text" maxLength={4000} value={text}
        onChange={(event) => setText(event.target.value)} />
        {workspace?.dataset && <Button variant="secondary" onClick={() => setText(workspace.dataset!.sample.join('\n').slice(0, 4000))}>Use dataset sample</Button>}
      </div>
    </Panel>
    {previewError && <div className="notice notice-error" role="alert">{previewError}</div>}
    {result ? <>
      <div className="comparison-summary" aria-live="polite">
        <span><ScanText size={17} /> <strong>{number(result.original.count)} → {number(result.modified.count)} tokens</strong></span>
        <span className={result.saved > 0 ? 'positive' : result.saved < 0 ? 'negative' : 'muted'}>
          {result.saved < 0 ? `${number(-result.saved)} extra` : `${number(result.saved)} saved`} · {number(result.reduction, 2)}% reduction
        </span>
        {loading && <small>Updating…</small>}
      </div>
      <div className="grid-two">
        <Panel title="Original tokenizer" action={<span className="badge">{result.original.count} tokens</span>}>
          <TokenStrip group={result.original} id="Original tokens" />
        </Panel>
        <Panel title={staged.length ? 'Modified with staged additions' : 'Current tokenizer'} action={<span className="badge accent-badge">{result.modified.count} tokens</span>}>
          <TokenStrip group={result.modified} id="Modified tokens" />
        </Panel>
      </div>
      <Panel title="Fragmented words" description="Words covered by two or more original tokens.">
        {result.fragments.length ? <div className="fragment-list">{result.fragments.map((item) =>
          <Button key={item.start} variant="secondary" disabled={staged.includes(item.term) || workspace?.model?.added.some(({ term }) => term === item.term)}
            onClick={() => stage([item.term])} title={`Stage ${item.term}`}>
            <Plus size={14} /><span className="mono">{item.term}</span><small>{item.original} → {item.modified}</small>
          </Button>)}</div> : <Empty icon={ScanText} title="No fragmented words in this text" />}
      </Panel>
    </> : !previewError && <Panel title="Token comparison"><Empty icon={ScanText}
      title={!modelId ? 'Import a model to inspect its tokenizer' : loading ? 'Tokenizing…' : 'Enter text to compare tokens'}>
      {!modelId && <Button variant="secondary" disabled={busy} onClick={() => navigate('models')}>Open Model Explorer</Button>}
    </Empty></Panel>}
  </>
}

export function VocabularyPage({ workspace, busy, staged, stage, unstage, task, navigate, error }: Actions) {
  const model = workspace?.model
  const [term, setTerm] = useState('')
  const [initialization, setInitialization] = useState<'mean' | 'random'>('mean')
  const file = useRef<HTMLInputElement>(null)

  async function loadList(input?: File) {
    if (!input) return
    if (input.size > 65536) { error('Vocabulary lists must be 64 KiB or smaller.'); return }
    try {
      const content = new TextDecoder('utf-8', { fatal: true }).decode(await input.arrayBuffer())
      const terms: unknown = input.name.toLowerCase().endsWith('.json') ? JSON.parse(content) : content.split(/\r?\n/)
      if (!Array.isArray(terms) || terms.some((item) => typeof item !== 'string')) {
        throw new Error('Use one term per line or a JSON array of strings.')
      }
      stage(terms)
    } catch (issue) { error((issue as Error).message) }
  }

  return <>
    <PageTitle title="Vocabulary Editor" description="Stage exact tokens, inspect their impact, and commit new embedding rows." />
    <div className="grid-two">
      <Panel title="Stage vocabulary" description="Case-sensitive terms match at word boundaries.">
        <div className="panel-body">
          <form className="form-row" onSubmit={(event) => { event.preventDefault(); stage([term]); setTerm('') }}>
            <Field label="New token"><Input value={term} onChange={(event) => setTerm(event.target.value)} placeholder="e.g. Microsegmentation" maxLength={80} required /></Field>
            <Button disabled={!term.trim()}><Plus size={16} /> Stage token</Button>
          </form>
          <input ref={file} aria-label="Import vocabulary list file" className="sr-only" tabIndex={-1} type="file" accept=".txt,.json"
            onChange={(event) => { void loadList(event.target.files?.[0]); event.target.value = '' }} />
          <Button variant="secondary" onClick={() => file.current?.click()}><Upload size={16} /> Import vocabulary list</Button>
          <p className="muted">TXT with one token per line, or a JSON string array.</p>
        </div>
      </Panel>
      <Panel title="Commit settings" description="Existing IDs, special tokens, and pretrained weights are preserved.">
        <div className="panel-body">
          <dl className="detail-grid compact">
            <div><dt>Base</dt><dd>{model ? number(model.vocabulary_size) : '—'}</dd></div>
            <div><dt>Current</dt><dd>{model ? number(model.current_vocabulary_size) : '—'}</dd></div>
            <div><dt>Proposed</dt><dd>{model ? number(model.current_vocabulary_size + staged.length) : '—'}</dd></div>
          </dl>
          <Field label="Embedding initialization">
            <select className="input" value={initialization} onChange={(event) => setInitialization(event.target.value as 'mean' | 'random')}>
              <option value="mean">Mean of original constituent embeddings</option><option value="random">Random initialization (experimental)</option>
            </select>
          </Field>
          <div className="actions">
            <Button disabled={busy || !model || !staged.length} onClick={async () => {
              const result = await task(() => api('/vocabulary', 'POST', { terms: staged, initialization }), 'Vocabulary committed')
              if (result) unstage(staged)
            }}><Layers3 size={16} /> Commit {staged.length || ''} {staged.length === 1 ? 'token' : 'tokens'}</Button>
            <Button variant="secondary" onClick={() => navigate('tokenizer')}>Preview tokens</Button>
          </div>
        </div>
      </Panel>
    </div>
    <Panel title="Staged tokens" action={staged.length > 0 && <Button variant="ghost" onClick={() => unstage(staged)}>Clear all</Button>}>
      {staged.length ? <div className="chip-line panel-body">{staged.map((item) => <span className="chip" key={item}>
        {item}<button type="button" aria-label={`Unstage ${item}`} onClick={() => unstage([item])}><X size={14} /></button>
      </span>)}</div> : <Empty icon={ListPlus} title="No staged tokens" detail="Stage terms from the Dataset Analyzer or enter a custom vocabulary." />}
    </Panel>
    <Panel title="Committed vocabulary" action={model?.added.length ? <Button variant="secondary" onClick={() => navigate('weights')}>Inspect embeddings</Button> : undefined}>
      {model?.added.length ? <div className="table-wrap"><table>
        <thead><tr><th>Token</th><th>ID</th><th>Initialization</th></tr></thead>
        <tbody>{model.added.map((item) => <tr key={item.id}><td className="mono">{item.term}</td><td>{item.id}</td><td>{item.initialization}</td></tr>)}</tbody>
      </table></div> : <Empty icon={Layers3} title="No additions committed" />}
    </Panel>
  </>
}
