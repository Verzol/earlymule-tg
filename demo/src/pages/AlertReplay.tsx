// Page 7: replay the daily alert list of a model and inspect an alerted account
import { useEffect, useMemo, useState } from 'react'
import { Select } from '@arclux/arc-ui-react/Select'
import { Option } from '@arclux/arc-ui-react/Option'
import { Button } from '@arclux/arc-ui-react/Button'
import { DATASETS, MODELS, OUTCOME_LABEL, loadJson, type AlertFile, type DatasetKey } from '../data'

export function AlertReplay() {
  const [dataset, setDataset] = useState<DatasetKey>('main')
  const [model, setModel] = useState('lgbm_cp')
  const [file, setFile] = useState<AlertFile | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [day, setDay] = useState(560)
  const [account, setAccount] = useState<number | null>(null)
  const [reveal, setReveal] = useState(false)

  useEffect(() => {
    loadJson<AlertFile>(`${dataset}/${model}.json`).then((f) => { setFile(f); setError(null) })
      .catch(() => { setFile(null); setError('Data for this choice is not built yet.') })
  }, [dataset, model])
  // A new dataset or model starts with no account selected
  const choose = <T,>(set: (v: T) => void) => (v: T) => { set(v); setAccount(null) }

  const days = useMemo(() => (file ? Object.keys(file.days).map(Number).sort((a, b) => a - b) : []), [file])
  const alerts = file?.days[String(day)] ?? []
  const mule = account != null ? file?.mules[String(account)] : undefined
  const transfers = account != null ? file?.timelines[String(account)] ?? [] : []

  return (
    <article>
      <div className="page-head"><div><h1>Alert replay</h1></div></div>
      <div className="controls">
        <Select label="Dataset" value={dataset} onArcChange={(e) => choose(setDataset)(e.detail.value as DatasetKey)}>
          {DATASETS.map((d) => <Option key={d.key} value={d.key}>{d.label}</Option>)}
        </Select>
        <Select label="Model" value={model} onArcChange={(e) => choose(setModel)(e.detail.value)}>
          {MODELS.map((m) => <Option key={m.key} value={m.key}>{m.label}</Option>)}
        </Select>
        {days.length > 0 && (
          <label className="day">
            <span className="field-label">Day {day}</span>
            <input type="range" min={days[0]} max={days[days.length - 1]} value={day}
                   onChange={(e) => { setDay(Number(e.target.value)); setAccount(null) }} />
          </label>
        )}
        <Button variant={reveal ? 'secondary' : 'primary'} onClick={() => setReveal(!reveal)}>{reveal ? 'Hide answers' : 'Show answers'}</Button>
      </div>
      {error && <p className="muted">{error}</p>}
      <div className="demo-grid">
        <ol className="alerts">
          {alerts.map((a) => (
            <li key={a.acct} onClick={() => setAccount(a.acct)} className={account === a.acct ? 'active' : ''}>
              <span className="rank">{a.rank}</span>
              <span className="acct">Account {a.acct}</span>
              <span className="score">{a.score.toFixed(2)}</span>
              {reveal && <span className={`tag ${a.outcome}`}>{OUTCOME_LABEL[a.outcome]}</span>}
            </li>
          ))}
        </ol>
        <section className="detail panel">
          {account == null ? <p className="muted">Select an alert to see the account's last 30 days.</p> : (
            <>
              <h2>Account {account}</h2>
              {reveal && mule && (
                <p>Mule ({mule.typology.replaceAll('_', ' ')}): first illicit inflow day {mule.onset},
                  first illicit outflow day {mule.first_outflow ?? '–'}, case ends day {mule.completion}.</p>
              )}
              <table className="transfers">
                <thead><tr><th>Day</th><th>Direction</th><th>Counterparty</th><th className="num">Amount</th></tr></thead>
                <tbody>
                  {transfers.map((t, i) => (
                    <tr key={i} className={[t[0] > day ? 'after' : '', reveal && t[4] ? 'illicit' : ''].join(' ')}>
                      <td>{t[0]}</td><td>{t[3] ? 'Out' : 'In'}</td><td>{t[1]}</td>
                      <td className="num">{t[2].toLocaleString('en-US', { maximumFractionDigits: 0 })}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </section>
      </div>
    </article>
  )
}
