// Page 8: known weaknesses of the data and the results
const ITEMS = [
  ['Simulated data', 'All results come from AMLSim. Its accounts behave more regularly than real customers.'],
  ['Remaining easy signals', 'On the main dataset, inflows from new partners still mark most mules; the harder levels remove much of this.'],
  ['Harder data', 'With many legitimate pass-through accounts, early detection falls to about one mule in four or fewer.'],
  ['No real bank data', 'Public real-world sets either lack mule timing or could not be used under the evaluation protocol.'],
  ['GPU runs', 'Graph models on GPU are not bit-for-bit repeatable across runs with the same seed.'],
]

export function Limitations() {
  return (
    <article>
      <div className="page-head"><div><h1>Limitations</h1></div></div>
      <dl className="limits">
        {ITEMS.map(([t, d]) => (<div key={t}><dt>{t}</dt><dd>{d}</dd></div>))}
      </dl>
    </article>
  )
}
