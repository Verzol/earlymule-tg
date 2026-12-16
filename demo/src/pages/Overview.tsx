// Page 1: what the product does, in one screen
export function Overview() {
  return (
    <article>
      <h1>Catch the mule before the money moves on</h1>
      <p className="lead">
        A money mule account receives illicit funds and forwards them. Once the first outflow leaves, the money is
        much harder to recover. EarlyMule-TG scores every account at the end of each day and hands an analyst
        a short list of new alerts, aiming to flag mules between their first illicit inflow and their first
        illicit outflow.
      </p>
      <div className="facts">
        <div><strong>10</strong><span>new alerts per day</span></div>
        <div><strong>30 days</strong><span>before an alerted account can be alerted again</span></div>
        <div><strong>180 days</strong><span>of test period, scored day by day</span></div>
      </div>
      <section className="diagram-slot">
        <h2>How money moves through a mule</h2>
        <p className="muted">Animated flow: source accounts, the mule, the exit, and the decision point at the end of each day.</p>
      </section>
    </article>
  )
}
