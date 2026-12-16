// Page 1: the problem, the animated life of a mule, and the headline result on each dataset
import { useEffect, useState } from 'react'
import { Card } from '@arclux/arc-ui-react/Card'
import { MuleFlow } from '../components/MuleFlow'
import { DATASETS, loadJson, type Summary } from '../data'

const CHAPTERS = [
  ['data', 'Data', 'The simulated bank: accounts, transfers, laundering patterns, three difficulty levels.'],
  ['eda', 'Exploratory analysis', 'How mules differ from normal accounts, and which differences were simulator shortcuts.'],
  ['method', 'Methodology', 'Point-in-time features, daily labels, time splits and the alert budget, step by step.'],
  ['system', 'System', 'The pipeline from simulator to alert list and the six models compared.'],
  ['results', 'Results', 'Early detection per model and dataset, with scarce labels and unseen patterns.'],
  ['replay', 'Alert replay', 'Replay the daily alert list and open any alerted account.'],
  ['limits', 'Limitations', 'What the results do and do not show.'],
]

export function Overview() {
  const [summary, setSummary] = useState<Summary | null>(null)
  useEffect(() => { loadJson<Summary>('summary.json').then(setSummary) }, [])
  const best = summary?.rows.find((r) => r.model === 'LightGBM + counterparty')

  return (
    <article>
      <p className="eyebrow">Bachelor thesis · money mule detection</p>
      <h1>Catch the mule <span className="gradient">before the money moves on</span></h1>
      <p className="lead">
        A money mule receives illicit funds and forwards them, often within a day or two. The system scores every
        account at the end of each day and gives analysts 10 new alerts. The goal is an alert after the first
        illicit inflow but before the first illicit outflow.
      </p>

      <MuleFlow />

      <section className="headline">
        <h2>How often the best model is in time</h2>
        <p className="muted">Share of mules alerted before their first illicit outflow, test period of 180 days,
          10 alerts per day, LightGBM with counterparty features, mean of three runs.</p>
        <div className="bars">
          {DATASETS.map((d) => {
            const c = best?.[d.key]
            return (
              <div key={d.key} className="bar-row">
                <span className="bar-label">{d.label}</span>
                <span className="bar-track">
                  <span className="bar-fill" style={{ width: `${(c?.before_forwarding ?? 0) * 100}%` }} />
                </span>
                <span className="bar-value">{c ? `${(c.before_forwarding * 100).toFixed(1)}%` : '–'}</span>
              </div>
            )
          })}
        </div>
      </section>

      <section>
        <h2>Read in order</h2>
        <div className="card-grid">
          {CHAPTERS.map(([path, title, text]) => (
            <Card key={path} href={`#/${path}`} interactive padding="md">
              <h3>{title}</h3>
              <p className="muted card-text">{text}</p>
            </Card>
          ))}
        </div>
      </section>
    </article>
  )
}
