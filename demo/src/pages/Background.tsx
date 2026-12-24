// Background: why mule accounts matter, the terms the thesis uses, the formal task and the papers it builds on
// (docs/research_plan.md sections 1, 6, 7, 10, 11; docs/evaluation_protocol.md sections 1-4)
import { Tex } from '../components/Tex'

const MOTIVATION = [
  ['Mules move illicit money', 'A mule account receives, passes on, spreads or cashes out illicit funds. Its profile and early history usually look normal, so checks on static attributes or single transfers miss it.'],
  ['The signal is in the network over time', 'Mules show up as patterns across transfers: many new senders, a quick switch from receiving to forwarding, short holding times, fan-in and fan-out, relay chains.'],
  ['Early is what counts', 'An alert before the money moves on leaves time to act. An alert after the case ends only documents the loss.'],
  ['The gap', 'Most work scores single transactions or labels accounts offline. Few studies score accounts for early detection with a strictly time-ordered evaluation.'],
  ['Practice in Vietnam', 'Circular 17/2024/TT-NHNN (amended by Circular 25/2025) lists, among suspicious signs, an account that receives from many accounts and forwards the money at once. The thesis uses this rule as a baseline.'],
]

const TERMS = [
  ['Money mule', 'An account with at least one illicit inflow and one illicit outflow in the same laundering case.'],
  ['Typology', 'The shape of a laundering flow: fan-in then fan-out, relay chain, collect and exit, collect and disperse, cycle.'],
  ['Onset', 'The day of the mule\'s first illicit transfer.'],
  ['First illicit outflow', 'The first day the mule passes illicit money on. The main metric asks for an alert before this day.'],
  ['Completion', 'The day of the mule\'s last illicit transfer.'],
  ['Point in time', 'Everything used to score day t is built from transfers up to the end of day t only.'],
  ['Temporal graph', 'Accounts as nodes, transfers as time-stamped edges, read in time order.'],
  ['Role transition', 'A change in how an account behaves, for example from receiver to relay, over time or between short and long windows.'],
  ['Lead time', 'Days from the first alert to completion. More is better.'],
  ['Label scarcity', 'Training with the labels of only 1% to 25% of the laundering cases.'],
  ['Regular account', 'An account with at least 20 transfers by the scoring day; the main population, so that activity volume alone cannot give a mule away.'],
  ['Hard negative', 'A case member that is not a mule (a source, an exit, a one-sided hub). It stays in the ranking as a negative.'],
]

const PAPERS = [
  ['STA-GT', 'Tian and Liu, IEEE TII 2024', 'Spatial graph structure, temporal encoding and Transformer attention for transaction fraud.', 'Adapted as a baseline; the thesis scores accounts, not transactions, and looks for early role changes.'],
  ['MLaD²', 'Luo et al., IEEE TIFS 2024', 'Account-level money laundering detection with contrastive pre-training and few labels.', 'Source of the label-scarcity protocol; the thesis adds time-ordered graphs and early detection.'],
  ['FiFrauD', 'Khodabandehlou and Hashemi G., ACM TKDD 2024', 'Unsupervised fraud detection on dynamic graph streams.', 'Source of the streaming, early-warning framing; the thesis models the mule life cycle.'],
  ['Spade+', 'IEEE TKDE 2024', 'Real-time fraud detection on dynamic graphs with low latency.', 'Reference for streaming design; not reproduced.'],
  ['SEFraud', 'ACM SIGKDD 2024', 'Self-explaining graph fraud detection.', 'Reference for explanations; outside the core scope.'],
  ['Grad', 'ACM Web Conference 2025', 'Relation diffusion against fraud camouflage.', 'Motivates robustness checks; not a baseline.'],
  ['TF-GNN', 'Neurocomputing 2026', 'Temporal feedback GNN for heterogeneous dynamic fraud graphs.', 'Related work; the thesis uses one account type.'],
]

export function Background() {
  return (
    <article>
      <div className="page-head"><div>
        <h1>Background</h1>
        <p>Why mule accounts are hard to catch early, the terms used across the portal, and the work this thesis builds on.</p>
      </div></div>

      <section className="box">
        <div className="box-head"><h2>Motivation</h2></div>
        <div className="box-body motive">
          {MOTIVATION.map(([h, d]) => <div key={h}><h3>{h}</h3><p>{d}</p></div>)}
        </div>
      </section>

      <div className="board">
        <section className="box">
          <div className="box-head"><h2>Task definition</h2><span>research plan §10–11</span></div>
          <div className="box-body formal">
            <p>Transfers arrive as a stream of events, each with sender, receiver, time and amount:</p>
            <Tex block>{String.raw`\mathcal{E}=\{e_1,\dots,e_N\},\quad e_i=(u_i,\,v_i,\,t_i,\,a_i)`}</Tex>
            <p>On day <Tex>t</Tex> only the past is visible; the graph and features use these events alone:</p>
            <Tex block>{String.raw`\mathcal{H}_{\le t}=\{e_i : t_i\le t\},\qquad G(t)=(V(t),\,E_{\le t})`}</Tex>
            <p>The model gives each account a risk score from what is visible:</p>
            <Tex block>{String.raw`\hat p_v(t)=P\big(y_v=1 \mid G(t),\,\mathcal{H}_{\le t}\big)`}</Tex>
            <p>Each day the 10 highest new scores become alerts. A mule counts as caught early if its first alert comes before its first illicit outflow:</p>
            <Tex block>{String.raw`\tau_v^{\text{alert}} < \tau_v^{\text{first outflow}}`}</Tex>
            <p className="muted small">The plan first asked for an alert before completion; the stricter target above was approved by the advisor on 15 Nov 2026.</p>
          </div>
        </section>
        <section className="box">
          <div className="box-head"><h2>Key terms</h2></div>
          <div className="box-body">
            <dl className="terms">{TERMS.map(([t, d]) => <div key={t}><dt>{t}</dt><dd>{d}</dd></div>)}</dl>
          </div>
        </section>
      </div>

      <section className="box">
        <div className="box-head"><h2>Papers the thesis builds on</h2><span>research plan §6–7</span></div>
        <div className="box-body">
          <table>
            <thead><tr><th>Paper</th><th>Source</th><th>What it does</th><th>How the thesis uses it</th></tr></thead>
            <tbody>{PAPERS.map(([n, s, w, u]) => <tr key={n}><td><strong>{n}</strong></td><td className="muted">{s}</td><td>{w}</td><td>{u}</td></tr>)}</tbody>
          </table>
        </div>
      </section>
    </article>
  )
}
