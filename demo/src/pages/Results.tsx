// Page 6: result table across datasets, from summary.json
import { useEffect, useState } from 'react'
import { DATASETS, loadJson, type Summary } from '../data'

export function Results() {
  const [summary, setSummary] = useState<Summary | null>(null)
  useEffect(() => { loadJson<Summary>('summary.json').then(setSummary) }, [])
  return (
    <article>
      <div className="page-head"><div><h1>Results</h1></div></div>
      <p className="lead">
        Share of mules alerted before their first illicit outflow, {summary?.k ?? 10} alerts per day, mean of three runs
        (range in brackets). Harder levels add legitimate accounts that look like mules.
      </p>
      {summary && (
        <table className="results">
          <thead>
            <tr><th>Model</th>{DATASETS.map((d) => <th key={d.key}>{d.label}</th>)}</tr>
          </thead>
          <tbody>
            {summary.rows.map((r) => (
              <tr key={r.model}>
                <td>{r.model}</td>
                {DATASETS.map((d) => {
                  const c = r[d.key]
                  return (
                    <td key={d.key} className="num">
                      {c ? <>{(c.before_forwarding * 100).toFixed(1)}%
                        <span className="range"> ({(c.range[0] * 100).toFixed(0)}–{(c.range[1] * 100).toFixed(0)})</span></> : '–'}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <ul className="takeaways">
        <li>No graph model is shown better than LightGBM with counterparty features on any dataset.</li>
        <li>Counterparty features (who pays the account, and how fresh those links are) lift LightGBM by 8–11 points on the main and moderate data.</li>
        <li>On the harder levels most mules are still caught before their case ends, but usually after the money has moved on.</li>
      </ul>
    </article>
  )
}
