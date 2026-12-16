import { Stat } from '@arclux/arc-ui-react/Stat'

// Page 2: the simulated bank, its laundering patterns and the difficulty levels (data_spec sections 1, 3, 12)
const FACTS = [
  ['96,344', 'accounts in one simulated bank'],
  ['1,789,235', 'transfers over 720 days'],
  ['3,059', 'illicit transfers in 500 laundering cases'],
  ['942', 'mules, 0.98% of all accounts'],
]
// Mule typologies: who counts as a mule in each pattern
const TYPOLOGIES = [
  ['Fan-in, fan-out', 'One hub collects from several sources and pays several exits', 150],
  ['Relay chain', 'Every account between source and exit passes the money on', 151],
  ['Collect and exit', 'One collector gathers funds and sends them to one exit', 150],
  ['Collect and disperse', 'A collector and its relays spread the money out', 170],
  ['Cycle', 'Money goes round a loop of accounts and returns', 321],
  ['Fan-in only, fan-out only', 'Hubs that only receive or only send: suspicious, but not mules', 0],
]

export function Data() {
  return (
    <article>
      <div className="page-head"><div><h1>A simulated bank with known mules</h1></div></div>
      <p className="lead">Real banks do not publish which accounts were mules or when they started. The data comes from
        AMLSim, a transaction simulator, changed so that every mule has a known first illicit inflow, first illicit
        outflow and end of case.</p>
      <div className="stat-grid">
        {FACTS.map(([v, l]) => <div key={l} className="panel"><Stat value={v} label={l} plain /></div>)}
      </div>
      <h2>Laundering patterns</h2>
      <table className="plain">
        <thead><tr><th>Pattern</th><th>What happens</th><th className="num">Mules</th></tr></thead>
        <tbody>{TYPOLOGIES.map(([n, t, m]) => <tr key={n}><td>{n}</td><td>{t}</td><td className="num">{m}</td></tr>)}</tbody>
      </table>
      <h2>Three difficulty levels</h2>
      <table className="plain">
        <thead><tr><th>Level</th><th>What changes</th></tr></thead>
        <tbody>
          <tr><td>Main</td><td>Normal accounts rarely receive from new partners (17% in a week); mules almost always do.</td></tr>
          <tr><td>Moderate</td><td>1,000 legitimate pass-through accounts that receive and forward like mules; new partners common for normal accounts.</td></tr>
          <tr><td>Hard</td><td>2,500 pass-through accounts; mules keep a larger share of the money and are reused across cases.</td></tr>
        </tbody>
      </table>
    </article>
  )
}
