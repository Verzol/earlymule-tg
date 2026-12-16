// Site shell: eight pages behind hash routes, side navigation, and a presentation mode driven by the arrow keys
import { useEffect, useState } from 'react'
import '@fontsource/ibm-plex-sans/400.css'
import '@fontsource/ibm-plex-sans/600.css'
import '@fontsource/ibm-plex-sans-condensed/600.css'
import '@fontsource/ibm-plex-mono/400.css'
import { Overview } from './pages/Overview'
import { Data } from './pages/Data'
import { Eda } from './pages/Eda'
import { Methodology } from './pages/Methodology'
import { System } from './pages/System'
import { Results } from './pages/Results'
import { AlertReplay } from './pages/AlertReplay'
import { Limitations } from './pages/Limitations'

const PAGES = [
  { path: 'overview', title: 'Overview', Component: Overview },
  { path: 'data', title: 'Data', Component: Data },
  { path: 'eda', title: 'Exploratory analysis', Component: Eda },
  { path: 'method', title: 'Methodology', Component: Methodology },
  { path: 'system', title: 'System', Component: System },
  { path: 'results', title: 'Results', Component: Results },
  { path: 'replay', title: 'Alert replay', Component: AlertReplay },
  { path: 'limits', title: 'Limitations', Component: Limitations },
]

// Index of the page named by the URL hash (#/findings), first page otherwise
function pageFromHash(): number {
  const i = PAGES.findIndex((p) => `#/${p.path}` === window.location.hash)
  return i < 0 ? 0 : i
}

export default function App() {
  const [index, setIndex] = useState(pageFromHash)
  const [present, setPresent] = useState(false)

  useEffect(() => {
    const onHash = () => setIndex(pageFromHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  // Presentation mode: arrows move between pages; P toggles; Escape leaves. Keys typed in inputs are ignored.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest('input, textarea')) return
      const go = (i: number) => { window.location.hash = `#/${PAGES[Math.max(0, Math.min(PAGES.length - 1, i))].path}` }
      if (e.key === 'p' || e.key === 'P') setPresent((v) => !v)
      else if (e.key === 'Escape') setPresent(false)
      else if (present && (e.key === 'ArrowRight' || e.key === 'PageDown')) go(index + 1)
      else if (present && (e.key === 'ArrowLeft' || e.key === 'PageUp')) go(index - 1)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [index, present])

  // A new page starts at its top
  useEffect(() => { window.scrollTo(0, 0) }, [index])

  const { Component, title } = PAGES[index]
  return (
    <div className={present ? 'shell present' : 'shell'}>
      {!present && (
        <nav className="sidebar">
          <a className="brand" href="#/overview">EarlyMule<span>TG</span></a>
          <p className="tagline">Early detection of money mule accounts on simulated bank data</p>
          <ol>
            {PAGES.map((p, i) => (
              <li key={p.path}>
                <a href={`#/${p.path}`} className={i === index ? 'active' : ''}>{p.title}</a>
              </li>
            ))}
          </ol>
          <button className="present-button" onClick={() => setPresent(true)}>Presentation mode <kbd>P</kbd></button>
          <a className="repo" href="https://github.com/Verzol/earlymule-tg" target="_blank" rel="noreferrer">Source code</a>
        </nav>
      )}
      <main className="page">
        <Component />
        {present && (
          <footer className="present-footer">
            <span>{index + 1} / {PAGES.length} · {title}</span>
            <span>← → to move · Esc to leave</span>
          </footer>
        )}
      </main>
    </div>
  )
}
