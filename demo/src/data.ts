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
// [day, counterparty, amount, outgoing, illicit]
export type Transfer = [number, number, number, boolean, boolean]
export type MuleFacts = { onset: number; first_outflow: number | null; completion: number; typology: string }
export type AlertFile = {
  dataset: string
  model: string
  k: number
  cooldown_days: number
  days: Record<string, Alert[]>
  mules: Record<string, MuleFacts>
  timelines: Record<string, Transfer[]>
}

export const OUTCOME_LABEL: Record<Outcome, string> = {
  mule_early: 'Mule, before first outflow',
  mule_late: 'Mule, already forwarding',
  mule_before_onset: 'Mule, before its case starts',
  mule_finished: 'Mule, case finished',
  case_member: 'Other case member',
  normal: 'Normal account',
}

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
