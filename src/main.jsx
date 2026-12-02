import { lazy, Suspense, useEffect, useMemo, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Notice } from './components'
import { useSnapshot } from './snapshots'
import logo from './logo.webp'
import './site.css'

const routes = [
  { path: '/', label: 'Home', page: lazy(() => import('./pages/Home.jsx')) },
  { path: '/Game_Predictions', label: 'Game Predictions', page: lazy(() => import('./pages/Games.jsx')) },
  { path: '/Pick_6', label: 'Pick 6', page: lazy(() => import('./pages/Pick6.jsx')) },
  { path: '/Standings', label: 'Standings', page: lazy(() => import('./pages/Standings.jsx')) },
  { path: '/Team_Stats', label: 'Team Stats', page: lazy(() => import('./pages/TeamStats.jsx')) },
  { path: '/Player_Stats', label: 'Player Stats', page: lazy(() => import('./pages/PlayerStats.jsx')) },
  { path: '/Model_Performance', label: 'Model Performance', page: lazy(() => import('./pages/ModelPerformance.jsx')) },
]

const locationPath = () => window.location.pathname.replace(/\/+$/, '') || '/'
const themeKey = 'betting-baseline-home-theme'
const themes = ['System', 'Light', 'Dark']
const navigation = [
  ['', routes.slice(0, 1)],
  ['Predictions', routes.slice(1, 3)],
  ['Stats', routes.slice(3, 6)],
  ['Models', routes.slice(6)],
]
const navIcons = ['⌂', '▣', '◇', '▥', '▥', '♙', '↗']

function getTheme() {
  try {
    return themes.find(value => value.toLowerCase() === localStorage.getItem(themeKey)) ?? 'System'
  } catch {
    return 'System'
  }
}

function App() {
  const [path, setPath] = useState(locationPath)
  const [menu, setMenu] = useState(() => matchMedia('(min-width: 48rem)').matches)
  const [theme, setTheme] = useState(getTheme)
  const snapshot = useSnapshot(null, 'catalog.json')
  const catalog = useMemo(() => snapshot.data && {
    ...snapshot.data, inventory: new Set(snapshot.data.files),
  }, [snapshot.data])
  const route = routes.find(item => item.path === path)
  const Page = route?.page

  useEffect(() => {
    const media = matchMedia('(prefers-color-scheme: dark)')
    const apply = () => {
      document.documentElement.dataset.theme = theme === 'System' ? (media.matches ? 'dark' : 'light') : theme.toLowerCase()
    }
    try {
      localStorage.setItem(themeKey, theme.toLowerCase())
    } catch {
      // The current tab can still apply the selected theme.
    }
    apply()
    media.addEventListener('change', apply)
    return () => media.removeEventListener('change', apply)
  }, [theme])

  useEffect(() => {
    const onPop = () => setPath(locationPath())
    addEventListener('popstate', onPop)
    return () => removeEventListener('popstate', onPop)
  }, [])

  useEffect(() => {
    document.title = path === '/' ? 'Betting Baseline - NBA Predictions'
      : `${route?.label ?? 'Page not found'} | Betting Baseline`
  }, [path, route])

  function navigate(event) {
    const target = event.target.closest('a')
    if (!target || target.origin !== window.location.origin || target.target || target.download ||
        event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey ||
        !routes.some(item => item.path === target.pathname)) return
    event.preventDefault()
    if (target.pathname !== path || target.search !== window.location.search) {
      history.pushState(null, '', target.pathname + target.search)
      setPath(target.pathname)
      window.scrollTo(0, 0)
    }
    if (!matchMedia('(min-width: 48rem)').matches) setMenu(false)
  }

  return <div className={menu ? 'site with-menu' : 'site'} onClick={navigate}>
    <a className="skip-link" href="#content">Skip to content</a>
    <header className="topbar">
      <a className="brand" href="/" aria-label="Betting Baseline home"><img src={logo} alt="" /></a>
      <button className="menu-button" aria-expanded={menu} aria-controls="site-nav" onClick={() => setMenu(!menu)}>☰ Menu</button>
      <details className="print-menu" onKeyDown={event => {
        if (event.key !== 'Escape' || !event.currentTarget.open) return
        event.currentTarget.open = false
        event.currentTarget.querySelector('summary').focus()
      }}>
        <summary aria-label="Main menu">⋮</summary>
        <button onClick={event => {
          const menu = event.currentTarget.closest('details')
          menu.open = false
          menu.querySelector('summary').focus()
          window.print()
        }}>Print</button>
      </details>
    </header>
    <aside className="sidebar" id="site-nav" hidden={!menu}>
      <a className="rail-brand" href="/" aria-label="Betting Baseline home"><img src={logo} alt="" /></a>
      <nav aria-label="Main navigation">{navigation.map(([group, items]) => <div className="nav-group" key={group}>
        {group && <div className="nav-label">{group}</div>}
        {items.map(item => <a key={item.path} href={item.path} aria-current={item.path === path ? 'page' : undefined}>
          <span aria-hidden="true">{navIcons[routes.indexOf(item)]}</span>{item.label}
        </a>)}
      </div>)}</nav>
      <fieldset className="theme-picker">
        <legend>Theme</legend>
        {['Light', 'Dark', 'System'].map(option => <label key={option}>
          <input type="radio" name="theme" checked={theme === option} onChange={() => setTheme(option)} />
          <span>{option}</span>
        </label>)}
      </fieldset>
    </aside>
    <main id="content" tabIndex={-1} aria-busy={snapshot.loading}>
      {snapshot.loading ? <Notice>Loading NBA data…</Notice> : snapshot.error ?
        <Notice tone="error">NBA data could not be loaded. Refresh the page to try again.</Notice> :
        Page ? <Suspense fallback={<Notice>Loading page…</Notice>}><Page key={path} catalog={catalog} /></Suspense> :
          <><h1>Page not found</h1><a href="/">Back to Betting Baseline</a></>}
      <footer>Powered by <a href="https://www.betting-oracle.com">Betting Oracle</a></footer>
    </main>
  </div>
}

createRoot(document.getElementById('root')).render(<App />)
