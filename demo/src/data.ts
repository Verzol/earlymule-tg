// Types and loaders of the precomputed JSON in public/data (written by demo/build_data.py)

export type DatasetKey = 'main' | 'moderate' | 'hard'

export const DATASETS: { key: DatasetKey; label: string }[] = [
  { key: 'main', label: 'Main dataset' },
  { key: 'moderate', label: 'Harder: moderate' },
  { key: 'hard', label: 'Harder: hard' },
]

export const MODELS = [
  { key: 'lgbm_cp', label: 'LightGBM + counterparty' },
  { key: 'lgbm', label: 'LightGBM' },
]

export type Cell = { before_forwarding: number; range: [number, number]; by_completion: number; seeds: number }
export type SummaryRow = { model: string } & Partial<Record<DatasetKey, Cell>>
export type Summary = { k: number; rows: SummaryRow[] }

export type Outcome = 'mule_early' | 'mule_late' | 'mule_before_onset' | 'mule_finished' | 'case_member' | 'normal'
export type Alert = { acct: number; rank: number; score: number; outcome: Outcome }
// [day, counterparty, amount, outgoing 0/1, illicit 0/1]
export type Transfer = [number, number, number, number, number]
export type MuleFacts = { onset: number; first_outflow: number | null; completion: number; typology: string }
export type AlertFile = {
  dataset: string
  model: string
  k: number
  cooldown_days: number
  days: Record<string, Alert[]>
  mules: Record<string, MuleFacts>
  timelines: Record<string, Transfer[]>
  ranks: Record<string, Record<string, number>> // account -> day -> daily rank, around its alerts
}

export const OUTCOME_LABEL: Record<Outcome, string> = {
  mule_early: 'Mule, before first outflow',
  mule_late: 'Mule, already forwarding',
  mule_before_onset: 'Mule, before its case starts',
  mule_finished: 'Mule, case finished',
  case_member: 'Other case member',
  normal: 'Normal account',
}

export const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`

const cache = new Map<string, Promise<unknown>>()

// Fetch a JSON file under public/data once and reuse the promise
export function loadJson<T>(path: string): Promise<T> {
  if (!cache.has(path)) {
    cache.set(path, fetch(`./data/${path}`).then((r) => {
      if (!r.ok) throw new Error(`${path}: ${r.status}`)
      return r.json()
    }))
  }
  return cache.get(path) as Promise<T>
}

// Data and Exploratory analysis pages (demo/build_explore.py)
export type Role = 'source' | 'relay' | 'destination' | 'collector' | 'disperser' | 'pass_through'
export type Member = { acct: number; role: Role; mule: boolean }
// members with their role; transfers as [from, to, day, amount] in day order
export type ExampleCase = { typology: string; alert: number; members: Member[]; transfers: [number, number, number, number][] }
export type DatasetFacts = {
  accounts: number; transfers: number; illicit: number; cases: number; mules: number; by_typology: Record<string, number>
}
export type CaseFile = { facts: DatasetFacts; cases: ExampleCase[] }

export type Share = { bins: number[]; missing: number; n: number }
export type Quartiles = [number | null, number | null, number | null]
export type FeatureKey = 'new_share_in_7d' | 'new_share_in_30d' | 'new_peers_in_7d' | 'n_in_7d' | 'n_in_30d'
  | 'days_since_last_in' | 'n_in_7d_over_30d' | 'fwd_3d_30d'
export type Distribution = {
  labels: string[]; mule: Share; control: Share; pass_through?: Share; by_typology: Record<string, Share>
}
export type EdaFile = {
  mules: number
  gaps: Record<string, { counts: number[]; median: number; same_day: number }>
  offsets: number[]
  trajectories: Record<string, { n: number[] } & Record<FeatureKey, Quartiles[]>>
  control_band: Record<FeatureKey, Quartiles>
  distributions: Record<FeatureKey, Distribution>
  ranks: { labels: string[]; bins: number[]; median: number; n: number; above: Record<string, number> }
  separation: { feature: string; auc: number; lower: boolean; median_mule: number | null; median_other: number | null }[]
}

export const TYPOLOGY_LABEL: Record<string, string> = {
  mule_fan_in_out: 'Fan-in, fan-out',
  mule_relay_chain: 'Relay chain',
  mule_collect_exit: 'Collect and exit',
  mule_collect_disperse: 'Collect and disperse',
  cycle: 'Cycle',
  fan_in: 'Fan-in only',
  fan_out: 'Fan-out only',
  pass_through: 'Pass-through group',
}
export const MULE_TYPOLOGIES = ['mule_fan_in_out', 'mule_relay_chain', 'mule_collect_exit', 'mule_collect_disperse', 'cycle']

export const FEATURE_INFO: Record<FeatureKey, { label: string; unit: 'share' | 'count' | 'days' }> = {
  new_share_in_7d: { label: 'Share of senders that are new, 7 days', unit: 'share' },
  new_share_in_30d: { label: 'Share of senders that are new, 30 days', unit: 'share' },
  new_peers_in_7d: { label: 'New senders, 7 days', unit: 'count' },
  n_in_7d: { label: 'Transfers received, 7 days', unit: 'count' },
  n_in_30d: { label: 'Transfers received, 30 days', unit: 'count' },
  days_since_last_in: { label: 'Days since the last transfer received', unit: 'days' },
  n_in_7d_over_30d: { label: 'Received in 7 days as a share of 30 days', unit: 'share' },
  fwd_3d_30d: { label: 'Share of money sent on within 3 days, 30 days', unit: 'share' },
}

// Strong features that are listed but have no chart of their own
export const OTHER_FEATURES: Record<string, string> = {
  new_peers_in_30d: 'New senders, 30 days',
  amt_in_7d: 'Amount received, 7 days',
  amt_in_7d_over_30d: 'Amount received in 7 days as a share of 30 days',
  peers_in_7d: 'Senders, 7 days',
  peers_in_7d_over_30d: 'Senders in 7 days as a share of 30 days',
  ent_in_7d: 'Spread of money over senders, 7 days',
  imbalance_7d: 'Balance of money sent and received, 7 days',
  imbalance_30d: 'Balance of money sent and received, 30 days',
}

// Alert replay (demo/build_replay.py). A transfer edge is [from, to, day, amount, illicit 0/1]
export type Edge = [number, number, number, number, number]
export type ModelKey = 'lgbm' | 'lgbm_cp' | 'emtg'
export type ReplayCase = {
  name: string; acct: number; day: number; first: number; last: number
  role: string | null // role of a case member that is not a mule
  mule: MuleFacts | null
  ranks: Partial<Record<ModelKey, Record<string, number>>>
  alerts: Record<ModelKey, number[]>
  transfers: Edge[]
}
// Model colours checked for colour-blind separation and contrast on both themes
export const MODEL_INFO: Record<ModelKey, { label: string; color: string }> = {
  lgbm: { label: 'LightGBM', color: '#2a78d6' },
  lgbm_cp: { label: 'LightGBM + counterparty', color: '#7a8a00' },
  emtg: { label: 'EarlyMule-TG', color: '#d6249f' },
}

// The mule followed on the Methodology page; transfers are [day, outgoing 0/1, amount, illicit 0/1]
export type MethodExample = {
  acct: number; day: number; first: number; last: number; onset: number; first_outflow: number; completion: number
  transfers: [number, number, number, number][]
  features: Record<string, Record<string, number | null>> // window in days -> feature -> value on `day`
  ranks: Record<ModelKey, Record<string, number>>
  alerts: Record<ModelKey, number[]>
}
