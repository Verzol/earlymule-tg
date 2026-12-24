// Research questions, hypotheses, the proposed architecture and where the final experiments left the plan
// (docs/research_plan.md sections 3, 4, 13-16; docs/evaluation_protocol.md; docs/problem_and_architecture_overview.md)
import { Tex } from '../components/Tex'

const RQS = [
  ['RQ1', 'Temporal graph value', 'Does temporal graph learning beat tabular models and static GNNs under a strictly time-ordered evaluation?'],
  ['RQ2', 'Multi-scale role transition', 'Do changes in an account\'s role across time scales add to a generic temporal graph representation?'],
  ['RQ3', 'Early detection', 'Can mules be flagged earlier in the laundering sequence while alerts stay useful to analysts?'],
  ['RQ4', 'Label scarcity', 'How well does the method hold up when only a small share of mule labels is known?'],
  ['RQ5', 'Generalisation', 'Do the learned representations stay useful on other data and other laundering patterns? (extension)'],
]
const HYPOTHESES = [
  ['H1', String.raw`\text{Temporal GNN} > \text{Static GNN} > \text{Tabular}`, 'on PR-AUC, Recall@K and mule recall'],
  ['H2', String.raw`\text{Temporal GNN} + \text{roles} > \text{Temporal GNN}`, 'most of all on pass-through, fan-in/fan-out and relay chains'],
  ['H3', String.raw`\text{role transition} \Rightarrow \downarrow \text{TTD},\ \uparrow \text{lead time}`, 'mules are flagged sooner and with more time left'],
  ['H4', String.raw`\text{EarlyMule-TG} > \text{supervised baselines}\ \text{with few labels}`, 'under the label-scarcity protocol'],
  ['H5', String.raw`\text{gains persist on external data}`, 'possibly smaller (extension)'],
]
const ARCH = [
  ['Inputs at day t', 'The transfer stream up to t, and behaviour summaries of each account over 1, 7 and 30 days.'],
  ['Temporal graph encoder', 'A TGN keeps a memory per account, updated only after each day\'s transfers.'],
  ['Multi-scale role', 'One small network per window, combined with attention into a role vector (receiver, collector, relay, distributor).'],
  ['Role transition', 'The change of the role vector against an earlier day or between windows, encoded into a transition vector.'],
  ['Fusion and head', 'Graph state, role and transition are combined and a classifier gives the daily risk score.'],
]
const CHANGES = [
  ['Target', 'Alert before the first illicit outflow, not only before completion (approved 15 Nov 2026).'],
  ['Alert policy', 'A fixed budget of 10 new accounts per day with a 30-day cooldown; the plan\'s score threshold is reported as well.'],
  ['Time windows', '1, 7 and 30 days instead of 1 hour, 24 hours and 7 days, because simulated transfers carry the day only.'],
  ['Population and split', 'Regular accounts, case sources and exits kept as hard negatives, one time split 60/15/25 with three runs.'],
  ['Final model', 'Gated fusion lowered the score and was dropped; the proposed model is the role-transition step, trained with plain BCE.'],
  ['Data', 'The IBM AML set was dropped after a feasibility check; harder AMLSim levels and confirmation draws were added.'],
]

export function Questions() {
  return (
    <article>
      <div className="page-head"><div>
        <h1>Research questions</h1>
        <p>What the thesis set out to test, the model it proposed, and what changed on the way to the final experiments.</p>
      </div></div>

      <div className="rq-grid">
        {RQS.map(([id, t, q]) => (
          <div key={id} className="kpi rq"><span className="rq-id">{id}</span><h3>{t}</h3><p>{q}</p></div>
        ))}
      </div>

      <div className="board">
        <section className="box">
          <div className="box-head"><h2>Hypotheses</h2><span>research plan §4</span></div>
          <div className="box-body">
            <table>
              <tbody>{HYPOTHESES.map(([id, f, n]) => (
                <tr key={id}><td className="rq-id">{id}</td><td><Tex>{f}</Tex><div className="muted small">{n}</div></td></tr>
              ))}</tbody>
            </table>
          </div>
        </section>
        <section className="box">
          <div className="box-head"><h2>Proposed model: EarlyMule-TG</h2><span>§13–16</span></div>
          <div className="box-body">
            <ol className="arch">{ARCH.map(([h, d]) => <li key={h}><strong>{h}</strong><span>{d}</span></li>)}</ol>
          </div>
        </section>
      </div>

      <section className="box">
        <div className="box-head"><h2>From plan to final experiments</h2></div>
        <div className="box-body">
          <dl className="terms two">{CHANGES.map(([t, d]) => <div key={t}><dt>{t}</dt><dd>{d}</dd></div>)}</dl>
        </div>
      </section>
    </article>
  )
}
