// Portal shell in a dashboard layout (icon rail, page sidebar, top bar with search) built from ARC UI components
import { useEffect, useState } from 'react'
import { Rail } from '@arclux/arc-ui-react/Rail'
import { Icon } from '@arclux/arc-ui-react/Icon'
import { Avatar } from '@arclux/arc-ui-react/Avatar'
import { Button } from '@arclux/arc-ui-react/Button'
import { IconButton } from '@arclux/arc-ui-react/IconButton'
import { ThemeToggle } from '@arclux/arc-ui-react/ThemeToggle'
import { CommandPalette } from '@arclux/arc-ui-react/CommandPalette'
import { CommandItem } from '@arclux/arc-ui-react/CommandItem'
import { Overview } from './pages/Overview'
import { Data } from './pages/Data'
import { Eda } from './pages/Eda'
import { Methodology } from './pages/Methodology'
import { System } from './pages/System'
import { Results } from './pages/Results'
import { AlertReplay } from './pages/AlertReplay'
import { Limitations } from './pages/Limitations'

// Pages in reading order; each belongs to one rail group
const PAGES = [
  { path: 'overview', title: 'Overview', icon: 'layout-dashboard', group: 'story', Component: Overview },
  { path: 'data', title: 'Data', icon: 'database', group: 'story', Component: Data },
  { path: 'eda', title: 'Exploratory analysis', icon: 'chart-scatter', group: 'story', Component: Eda },
  { path: 'method', title: 'Methodology', icon: 'list-checks', group: 'method', Component: Methodology },
  { path: 'system', title: 'System and models', icon: 'workflow', group: 'method', Component: System },
  { path: 'results', title: 'Results', icon: 'chart-column', group: 'evidence', Component: Results },
  { path: 'replay', title: 'Alert replay', icon: 'circle-play', group: 'evidence', Component: AlertReplay },
  { path: 'limits', title: 'Limitations', icon: 'triangle-alert', group: 'evidence', Component: Limitations },
]
const GROUPS = [
  { value: 'story', label: 'Story', icon: 'book-open' },
  { value: 'method', label: 'Method', icon: 'flask-conical' },
  { value: 'evidence', label: 'Evidence', icon: 'trophy' },
]

// Index of the page named by the URL hash (#/results), first page otherwise
function pageFromHash(): number {
  const i = PAGES.findIndex((p) => `#/${p.path}` === window.location.hash)
  return i < 0 ? 0 : i
}
const go = (path: string) => { window.location.hash = `#/${path}` }

export default function App() {
  const [index, setIndex] = useState(pageFromHash)
  const [present, setPresent] = useState(false)
  const [search, setSearch] = useState(false)

  useEffect(() => {
    const onHash = () => setIndex(pageFromHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  // A new page starts at its top
  useEffect(() => { window.scrollTo(0, 0) }, [index])

  // Keys: Ctrl+K search; P presentation; arrows move pages while presenting; Escape leaves. Fields keep their keys.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); setSearch(true); return }
      if ((e.target as HTMLElement).closest('input, textarea, arc-select, arc-command-palette')) return
      const step = (i: number) => go(PAGES[Math.max(0, Math.min(PAGES.length - 1, i))].path)
      if (e.key === 'p' || e.key === 'P') setPresent((v) => !v)
      else if (e.key === 'Escape') setPresent(false)
      else if (present && (e.key === 'ArrowRight' || e.key === 'PageDown')) step(index + 1)
      else if (present && (e.key === 'ArrowLeft' || e.key === 'PageUp')) step(index - 1)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [index, present])

  const { Component, title, path, group } = PAGES[index]
  const groupLabel = GROUPS.find((g) => g.value === group)!.label

  if (present) {
    return (
      <main className="present">
        <Component />
        <footer className="present-footer">
          <span>{String(index + 1).padStart(2, '0')} / {String(PAGES.length).padStart(2, '0')} · {title}</span>
          <span>← → move · Esc leave</span>
        </footer>
      </main>
    )
  }

  return (
    <div className="shell">
      {/* 1. Icon rail: the three parts of the story */}
      <aside className="rail">
        <a className="logo" href="#/overview" aria-label="EarlyMule TG home">EM</a>
        <Rail label="Parts" value={group} items={GROUPS}
              onArcChange={(e) => go(PAGES.find((p) => p.group === e.detail.value)!.path)} />
      </aside>

      {/* 2. Page sidebar: every page, grouped, with the project card at the bottom */}
      <nav className="side" aria-label="Pages">
        <div className="side-title">EarlyMule TG</div>
        {GROUPS.map((g) => (
          <section key={g.value}>
            <h4 className="side-heading">{g.label}</h4>
            {PAGES.filter((p) => p.group === g.value).map((p) => (
              <a key={p.path} href={`#/${p.path}`} className={p.path === path ? 'side-link active' : 'side-link'}>
                <Icon name={p.icon} size="sm" />{p.title}
              </a>
            ))}
          </section>
        ))}
        <div className="side-card">
          <Avatar name="Early Mule" size="md" shape="rounded" />
          <div><strong>EarlyMule-TG</strong><span>Bachelor thesis · 2027</span></div>
        </div>
      </nav>

      {/* 3. Top bar: breadcrumb, page search, actions */}
      <header className="topbar">
        <div className="crumbs"><span>{groupLabel}</span><Icon name="chevron-right" size="xs" /><strong>{title}</strong></div>
        <button className="search" onClick={() => setSearch(true)}>
          <Icon name="search" size="sm" /><span>Search pages…</span><kbd>Ctrl K</kbd>
        </button>
        <div className="top-actions">
          <IconButton name="github" label="Source code" variant="ghost" href="https://github.com/Verzol/earlymule-tg" />
          <ThemeToggle size="sm" iconOnly />
          <Button variant="primary" size="sm" onClick={() => setPresent(true)}>Present</Button>
        </div>
      </header>

      <main className="content"><Component /></main>

      <CommandPalette open={search} placeholder="Go to a page" onArcClose={() => setSearch(false)}
                      onArcSelect={(e) => { go(e.detail.value); setSearch(false) }}>
        {PAGES.map((p) => <CommandItem key={p.path} value={p.path} label={p.title} icon={p.icon} />)}
      </CommandPalette>
    </div>
  )
}
