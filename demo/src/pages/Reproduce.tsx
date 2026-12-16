// Page 7: where the code, data and runs live
export function Reproduce() {
  return (
    <article>
      <h1>Reproduce</h1>
      <ul className="links">
        <li><a href="https://github.com/Verzol/earlymule-tg" target="_blank" rel="noreferrer">Source code on GitHub</a></li>
        <li>Training runs: Kaggle notebooks (CPU for LightGBM, T4 GPU for graph models)</li>
        <li>Every run is logged in <code>experiments/experiments.csv</code> with its commit and seed</li>
      </ul>
      <pre><code>{`pip install -e .
python -m earlymule.models.lightgbm_export --data <export folder>
python -m earlymule.evaluation.import_scores --from <run folder>
python demo/build_data.py`}</code></pre>
    </article>
  )
}
