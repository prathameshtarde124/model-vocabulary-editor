import { useId, useState } from 'react'
import { ArrowUpRight } from 'lucide-react'
import { number } from '../lib'
import type { Page, Workspace } from '../types'
import { Button } from './ui/button'

export const productName = 'In Other Words'

export function BrandLink({ href = "/" }: { href?: string }) {
  return <a className="brand" href={href} aria-label={`${productName} overview`}>
    <img className="brand-icon" src="/assets/mve-icon.svg" width={42} height={42} alt="" />
    <strong>{productName}</strong>
  </a>
}

export function AssemblyLogo() {
  const gradient = useId()

  return <svg className="assembly-logo" viewBox="-82 -30 932 392" aria-hidden="true">
    <defs>
      <linearGradient id={gradient} x1="0" x2="1">
        <stop offset="0" stopColor="#b94406" />
        <stop offset=".42" stopColor="#ff7518" />
        <stop offset="1" stopColor="#ffad4b" />
      </linearGradient>
    </defs>
    <path className="assembly-bridge" fill={`url(#${gradient})`} d="M309 121c68-4 114-43 162-101l27 89c-32 9-51 29-51 58v45c-61 5-100 41-134 81-12 15-24 25-38 31l-5-111c24 0 39-20 39-45z" />
    <path className="assembly-left" fill="#242424" d="M101 0h139c42 0 70 26 70 64v57H119c-26 0-47 20-47 46s21 46 47 46h151c29 0 50 19 50 44 0 19-11 40-25 54-14 13-33 21-54 21H101C45 332 0 288 0 232V100C0 45 45 0 101 0z" />
    <path className="assembly-right" fill="#242424" d="M524 0h144c55 0 100 45 100 100v132c0 56-45 100-100 100H518c-40 0-71-30-71-68v-51h199c25 0 46-20 46-46s-21-46-46-46H494c-12 0-23 3-30 9-17-6-25-22-25-40 0-23 12-48 31-68 15-15 32-22 54-22z" />
  </svg>
}

const guide = [
  { title: 'Base model', detail: 'Inspect the original tokenizer and embedding dimensions before editing.', page: 'models', left: '23%', top: '29%' },
  { title: 'Vocabulary edits', detail: 'Add terms and train their new embedding rows while preserving the original weights.', page: 'vocabulary', left: '37%', top: '73%' },
  { title: 'Export', detail: 'Benchmark the result, then download the verified Hugging Face checkpoint.', page: 'export', left: '76%', top: '29%' },
] as const

export function LogoGuide({ navigate, workspace }: { navigate?: (page: Page) => void; workspace?: Workspace | null }) {
  const [step, setStep] = useState(0)
  const explanationId = useId()
  const selected = guide[step]
  const model = workspace?.model
  const benchmark = workspace?.benchmark
  const observations = {
    models: model && `${model.id.split('/').pop()} · ${number(model.vocabulary_size)} original tokens`,
    vocabulary: model && `${number(model.added.length)} committed ${model.added.length === 1 ? 'token' : 'tokens'}`,
    export: workspace?.export?.verified ? 'Checkpoint verified and ready to download' : benchmark &&
      `${number(benchmark.original.tokens)} → ${number(benchmark.modified.tokens)} tokens on held-out text`,
  }
  const observation = observations[selected.page]

  return <div className="logo-guide">
    <div className="logo-geometry" aria-label="Explore the model editing stages" role="group">
      <AssemblyLogo />
      {guide.map(({ title, left, top }, index) => <button
        className="logo-point"
        type="button"
        key={title}
        style={{ left, top }}
        aria-label={title}
        aria-pressed={index === step}
        aria-controls={explanationId}
        onClick={() => setStep(index)}
      />)}
    </div>
    <div className="logo-explanation" id={explanationId} aria-live="polite">
      <div>
        <strong>{selected.title}</strong>
        <p>{selected.detail}</p>
        {observation && <small className="logo-observation">{observation}</small>}
      </div>
      {navigate && <Button variant="ghost" aria-label={`Open ${selected.title.toLowerCase()} workspace`}
        onClick={() => navigate(selected.page)}><ArrowUpRight size={16} /></Button>}
    </div>
  </div>
}
