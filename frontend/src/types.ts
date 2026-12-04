export type JobKind = 'import' | 'analyze' | 'training' | 'benchmark' | 'export'

export type Job = {
  id: string; kind: JobKind; status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  completed: number; total: number; message: string; losses: number[]; error: string | null;
}

export type Added = { id: number; term: string; initialization: 'mean' | 'random' }

export type Model = {
  id: string; revision: string | null; architecture: string; parameters: number;
  vocabulary_size: number; current_vocabulary_size: number; embedding_dimensions: number;
  context_length: number; model_bytes: number; special_tokens: Record<string, string>;
  tied_embeddings: boolean; added: Added[];
  training: { seconds: number; steps: number; losses: number[]; device: string; original_weights_verified: boolean } | null;
}

export type Dataset = {
  name: string; bytes: number; records: number; training_records: number;
  evaluation_records: number; sample: string[];
}

export type Recommendation = {
  token: string; priority: 'high' | 'medium' | 'low'; domain: string;
  semantic_importance: string | null; source: 'gemini' | 'local';
  explanation: string; frequency: number; original_tokens: number; potential_savings: number;
}

export type Analysis = {
  recommendations: Recommendation[]; source: 'gemini' | 'local'; warning: string | null;
  analyzed_records: number; analyzed_tokens: number;
}

export type Token = { id: number; piece: string; start: number; end: number; added: boolean }
export type TokenGroup = { count: number; tokens: Token[] }

export type Inspection = {
  original: TokenGroup; modified: TokenGroup; saved: number; reduction: number;
  fragments: { term: string; start: number; end: number; original: number; modified: number }[];
}

export type Embedding = {
  id: number; token: string; editable: boolean; dimensions: number; mean: number; std: number;
  norm: number; min: number; max: number; similarity: number | null; compare_id: number | null;
  original_ids: number[]; values: number[];
}

export type Metrics = {
  tokens: number; tokens_per_sentence: number; vocabulary_size: number; model_bytes: number;
  inference_ms: number; generation_tokens_per_second: number; nll_per_byte: number;
  bits_per_byte: number; generation_sample: string;
}

export type Benchmark = {
  original: Metrics; modified: Metrics; token_reduction: number; evaluation_sentences: number;
  available_sentences: number; evaluated_bytes: number; generation_prompt: string; generation_tokens: number;
  repetitions: number; device: string; training_seconds: number | null;
}

export type Workspace = {
  model: Model | null; dataset: Dataset | null; analysis: Analysis | null; benchmark: Benchmark | null;
  job: Job | null; export: { bytes: number; verified: boolean } | null;
  settings: {
    default_model: string; gemini_configured: boolean; gemini_model: string;
    cuda: boolean; upload_limit: number; torch_threads: number;
  };
}

export type Page = 'overview' | 'models' | 'dataset' | 'tokenizer' | 'vocabulary' |
  'weights' | 'training' | 'benchmark' | 'export' | 'settings'

export type Actions = {
  workspace: Workspace | null;
  busy: boolean;
  staged: string[];
  stage: (terms: string[]) => void;
  unstage: (terms: string[]) => void;
  task: <T>(action: () => Promise<T>, message?: string) => Promise<T | null>;
  navigate: (page: Page) => void;
  error: (message: string) => void;
  useGemini: boolean;
  setGemini: (enabled: boolean) => void;
}

export type AuthStatus = {
  configured: boolean
  required: boolean
  user: { sub: string; email: string; name: string } | null
}
