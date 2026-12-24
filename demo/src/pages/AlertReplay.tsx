// Alert replay page: chosen sample cases with three models, or the daily alert list of one model; one account replayed by day
import { useEffect, useMemo, useState } from 'react'
import { SegmentedControl } from '@arclux/arc-ui-react/SegmentedControl'
import { Select } from '@arclux/arc-ui-react/Select'
import { Option } from '@arclux/arc-ui-react/Option'
import { Button } from '@arclux/arc-ui-react/Button'
import { AccountReplay } from '../components/AccountReplay'
import type { RankSeries } from '../components/RankChart'
import {
  MODELS, MODEL_INFO, OUTCOME_LABEL, loadJson, type AlertFile, type DatasetKey, type Edge, type ModelKey, type ReplayCase,
} from '../data'

const BEFORE = 30
const AFTER = 6
const LAST_DAY = 719
type Mode = 'cases' | 'daily'

export function AlertReplay() {
  const [mode, setMode] = useState<Mode>('cases')
  const [dataset, setDataset] = useState<DatasetKey>('main')
  const [reveal, setReveal] = useState(true)
  const [cases, setCases] = useState<{ key: DatasetKey; list: ReplayCase[] } | null>(null)
  const [index, setIndex] = useState(0)
  const [model, setModel] = useState<'lgbm' | 'lgbm_cp'>('lgbm_cp')
  const [loaded, setLoaded] = useState<{ key: string; file: AlertFile } | null>(null)
  const [day, setDay] = useState(560)
  const [account, setAccount] = useState<number | null>(null)

  // Late answers of an earlier choice are dropped
  useEffect(() => {
    let live = true
    loadJson<ReplayCase[]>(`${dataset}/replay.json`).then((list) => { if (live) setCases({ key: dataset, list }) })
    return () => { live = false }
  }, [dataset])
  const fileKey = `${dataset}/${model}`
  useEffect(() => {
    if (mode !== 'daily') return
    let live = true
    loadJson<AlertFile>(`${fileKey}.json`).then((file) => { if (live) setLoaded({ key: fileKey, file }) })
    return () => { live = false }
  }, [mode, fileKey])

  const file = loaded?.key === fileKey ? loaded.file : null
  const days = useMemo(() => (file ? Object.keys(file.days).map(Number).sort((a, b) => a - b) : []), [file])
  const alerts = file?.days[String(day)] ?? []
  const chosen = alerts.find((a) => a.acct === account) ?? alerts[0]
  const sample = cases?.key === dataset ? cases.list[Math.min(index, cases.list.length - 1)] : undefined

  // Answers start visible on the sample cases, which are named after them, and hidden on the daily list
  const switchMode = (m: Mode) => { setMode(m); setReveal(m === 'cases') }
  const switchDataset = (d: DatasetKey) => { setDataset(d); setIndex(0); setAccount(null) }

  // The daily list holds one run of one model; its transfers are turned into the same edges as the sample cases
  const daily = useMemo(() => {
    if (!file || !chosen) return null
    const first = Math.max(0, day - BEFORE), last = Math.min(LAST_DAY, day + AFTER)
    const inside = (d: number) => d >= first && d <= last
    const id = String(chosen.acct)
    const edges: Edge[] = (file.timelines[id] ?? []).filter((t) => inside(t[0]))
      .map(([d, peer, amount, out, bad]) => (out ? [chosen.acct, peer, d, amount, bad] : [peer, chosen.acct, d, amount, bad]))
    const ranks = Object.fromEntries(Object.entries(file.ranks[id] ?? {}).filter(([d]) => inside(Number(d))))
    const alertDays = Object.entries(file.days).filter(([d, l]) => inside(Number(d)) && l.some((a) => a.acct === chosen.acct)).map(([d]) => Number(d))
    return { first, last, edges, series: [{ name: MODEL_INFO[model].label, color: MODEL_INFO[model].color, ranks, alerts: alertDays }] }
  }, [file, chosen, day, model])

  const sampleSeries: RankSeries[] = sample ? (Object.keys(MODEL_INFO) as ModelKey[]).map((m) => (
    { name: MODEL_INFO[m].label, color: MODEL_INFO[m].color, ranks: sample.ranks[m] ?? {}, alerts: sample.alerts[m] })) : []

  return (
    <article>
      <div className="page-head">
        <div><h1>Alert replay</h1>
          <p>Follow one account day by day: how the models ranked it, when they raised an alert, and where the money went.</p></div>
        <Button variant={reveal ? 'secondary' : 'primary'} onClick={() => setReveal(!reveal)}>{reveal ? 'Hide answers' : 'Show answers'}</Button>
      </div>

      <div className="filters">
        <div><span className="field-label">View</span>
          <SegmentedControl value={mode} aria-label="View" onArcChange={(e) => switchMode(e.detail.value as Mode)}>
            <Option value="cases">Sample cases</Option><Option value="daily">Daily alerts</Option>
          </SegmentedControl></div>
        <div><span className="field-label">Dataset</span>
          <SegmentedControl value={dataset} aria-label="Dataset" onArcChange={(e) => switchDataset(e.detail.value as DatasetKey)}>
            <Option value="main">Main</Option><Option value="moderate">Moderate</Option><Option value="hard">Hard</Option>
          </SegmentedControl></div>
        {mode === 'daily' && (
          <Select className="model-select" label="Model" value={model} onArcChange={(e) => { setModel(e.detail.value as 'lgbm' | 'lgbm_cp'); setAccount(null) }}>
            {MODELS.map((m) => <Option key={m.key} value={m.key}>{m.label}</Option>)}
          </Select>
        )}
        {mode === 'daily' && days.length > 0 && (
          <label className="day"><span className="field-label">Alerts of day {day}</span>
            <input type="range" min={days[0]} max={days[days.length - 1]} value={day}
                   onChange={(e) => { setDay(Number(e.target.value)); setAccount(null) }} /></label>
        )}
      </div>

      <div className="replay-grid">
        {mode === 'cases' ? (
          <section className="box">
            <div className="box-head"><h2>Cases</h2><span>{dataset === 'main' ? 'thesis case study' : 'chosen by rule'}</span></div>
            <ul className="pick two-line">
              {(cases?.key === dataset ? cases.list : []).map((c, i) => (
                <li key={c.acct}><button className={c === sample ? 'on' : ''} aria-pressed={c === sample} onClick={() => setIndex(i)}>
                  <span>{c.name}</span><small>Account {c.acct}, day {c.day}</small></button></li>
              ))}
            </ul>
          </section>
        ) : (
          <section className="box">
            <div className="box-head"><h2>10 alerts</h2><span>day {day}</span></div>
            <ol className="pick two-line">
              {alerts.map((a) => (
                <li key={a.acct}><button className={a === chosen ? 'on' : ''} aria-pressed={a === chosen} onClick={() => setAccount(a.acct)}>
                  <span>{a.rank}. Account {a.acct}</span>
                  <small className={reveal ? `tag ${a.outcome}` : ''}>{reveal ? OUTCOME_LABEL[a.outcome] : `Score ${a.score.toFixed(2)}`}</small>
                </button></li>
              ))}
            </ol>
          </section>
        )}
        {mode === 'cases' && sample && (
          <AccountReplay key={`${dataset}-${sample.acct}`} acct={sample.acct} title={sample.name} start={sample.day} first={sample.first} last={sample.last}
                         series={sampleSeries} edges={sample.transfers} mule={sample.mule} role={sample.role} reveal={reveal} agreed />
        )}
        {mode === 'daily' && daily && chosen && (
          <AccountReplay key={`${fileKey}-${day}-${chosen.acct}`} acct={chosen.acct} title={`Alert ${chosen.rank} of day ${day}`} start={day} first={daily.first}
                         last={daily.last} series={daily.series} edges={daily.edges} mule={file?.mules[String(chosen.acct)] ?? null}
                         role={chosen.outcome === 'case_member' ? 'a member' : null} reveal={reveal} agreed={false} />
        )}
      </div>
    </article>
  )
}
