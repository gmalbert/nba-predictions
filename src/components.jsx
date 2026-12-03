import { lazy, Suspense, useEffect, useId, useRef, useState } from 'react'
import { byNumber, number } from './snapshots'

const Plot = lazy(() => import('./plot.jsx'))
export const colors = ['#1d428a', '#c8102e', '#148453', '#b65b07', '#7155b4']

export function PageTitle({ title, children }) {
  return <header className="page-title"><h1>{title}</h1>{children && <p>{children}</p>}</header>
}

export function Notice({ children, tone = 'info' }) {
  return <p className={`notice ${tone}`} role={tone === 'error' ? 'alert' : 'status'}>{children}</p>
}

export function DataState({ result, empty, children }) {
  if (result.loading) return <Notice>Loading data…</Notice>
  if (result.error) return <Notice tone="error">{result.error.message}</Notice>
  if (empty) return <Notice>{empty}</Notice>
  return children
}

export function Filters({ children }) {
  return <div className="filters">{children}</div>
}

export function Select({ label, value, onChange, options, disabled }) {
  const id = useId()
  return <div className="field"><label htmlFor={id}>{label}</label>
    <select id={id} value={value} disabled={disabled} onChange={event => onChange(event.target.value)}>
      {options.map(option => {
        const item = typeof option === 'object' ? option : { value: option, label: option }
        return <option key={item.value} value={item.value}>{item.label}</option>
      })}
    </select>
  </div>
}

export function Field({ label, value, onChange, type = 'text', ...props }) {
  const id = useId()
  return <div className="field"><label htmlFor={id}>{label}</label>
    <input id={id} type={type} value={value} onChange={event => onChange(event.target.value)} {...props} />
  </div>
}

export function Range({ label, value, onChange, min, max }) {
  const id = useId()
  return <div className="field"><span><label htmlFor={id}>{label}</label> <output htmlFor={id}>{value}</output></span>
    <input id={id} type="range" min={min} max={max} value={value} onChange={event => onChange(Number(event.target.value))} />
  </div>
}

export function Check({ label, value, onChange, disabled }) {
  return <label className="check"><input type="checkbox" checked={value} disabled={disabled}
    onChange={event => onChange(event.target.checked)} />{label}</label>
}

export function Choices({ label, value, onChange, options }) {
  const id = useId()
  return <fieldset className="choices"><legend>{label}</legend>
    {options.map(option => <label key={option}><input type="radio" name={id} value={option}
      checked={value === option} onChange={() => onChange(option)} />{option}</label>)}
  </fieldset>
}

export function Tabs({ items }) {
  const [selected, select] = useState(0)
  const [visited, setVisited] = useState([0])
  const prefix = useId()
  const buttons = useRef([])
  function activate(index) {
    select(index)
    setVisited(previous => previous.includes(index) ? previous : [...previous, index])
  }
  function onKey(event, index) {
    const keys = { ArrowLeft: (index + items.length - 1) % items.length, ArrowRight: (index + 1) % items.length,
      Home: 0, End: items.length - 1 }
    const next = keys[event.key]
    if (next === undefined) return
    event.preventDefault()
    activate(next)
    buttons.current[next]?.focus()
  }
  return <>
    <div className="tabs" role="tablist">
      {items.map(([label], index) => <button key={label} ref={button => { buttons.current[index] = button }}
        id={`${prefix}-tab-${index}`} role="tab" aria-controls={`${prefix}-panel-${index}`}
        aria-selected={selected === index} tabIndex={selected === index ? 0 : -1}
        onClick={() => activate(index)} onKeyDown={event => onKey(event, index)}>{label}</button>)}
    </div>
    {items.map(([label, content], index) => <section className="tab-panel" key={label} role="tabpanel"
      id={`${prefix}-panel-${index}`} aria-labelledby={`${prefix}-tab-${index}`} hidden={selected !== index}>
      {visited.includes(index) && content}
    </section>)}
  </>
}

export function Metric({ label, value, delta, help, tone }) {
  return <div className="metric" title={help}><span>{label}</span><strong>{value ?? '—'}</strong>
    {delta != null && <small className={tone}>{delta}</small>}</div>
}

export function Metrics({ items }) {
  return <div className="metrics">{items.map(item => <Metric key={item[0]} label={item[0]} value={item[1]}
    delta={item[2]} help={item[3]} />)}</div>
}

export function Details({ title, children, open = false }) {
  const [expanded, setExpanded] = useState(open)
  return <details className="details" open={expanded} onToggle={event => setExpanded(event.currentTarget.open)}>
    <summary>{title}</summary>{expanded && <div className="details-body">{children}</div>}
  </details>
}

export function DataTable({ rows, columns, label = 'Data table', empty = 'No data available.', highlight }) {
  const [sort, setSort] = useState(null)
  const [query, setQuery] = useState('')
  const table = useRef(null)
  if (!rows.length) return <Notice>{empty}</Notice>
  const fields = (columns ?? Object.keys(rows[0])).map(column =>
    typeof column === 'string' ? [column, column] : column).filter(([key]) => rows.some(row => key in row))
  const term = query.trim().toLowerCase()
  const matching = term ? rows.filter(row => fields.some(([key]) => String(row[key] ?? '').toLowerCase().includes(term))) : rows
  const values = sort && fields.some(([key]) => key === sort.key) ? [...matching].sort((a, b) => {
    const { key, ascending } = sort
    if (number(a[key]) !== null || number(b[key]) !== null) return byNumber(key, ascending)(a, b)
    return (ascending ? 1 : -1) * String(a[key] ?? '').localeCompare(String(b[key] ?? ''), undefined, { numeric: true })
  }) : matching
  function toggleSort(key) {
    setSort({ key, ascending: sort?.key === key ? !sort.ascending : true })
  }
  function download() {
    const quote = value => {
      const text = String(value ?? '')
      const safe = typeof value === 'string' && /^[=+@\-\t\r]/.test(text) ? "'" + text : text
      return '"' + safe.replaceAll('"', '""') + '"'
    }
    const csv = [fields.map(([, name]) => quote(name)), ...values.map(row => fields.map(([key]) => quote(row[key])))]
      .map(line => line.join(',')).join('\r\n')
    const url = URL.createObjectURL(new Blob(['\uFEFF', csv], { type: 'text/csv;charset=utf-8' }))
    const link = document.createElement('a')
    link.href = url
    link.download = label.toLowerCase().replace(/[^a-z0-9]+/g, '-') + '.csv'
    link.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
  return <div className="table-shell" ref={table}>
    <details className="table-tools"><summary>Table tools</summary>
      <div><Field label="Find in table" type="search" value={query} onChange={setQuery} />
        <button onClick={download}>Download CSV</button>
        {document.fullscreenEnabled && <button onClick={() => {
          if (document.fullscreenElement) document.exitFullscreen()
          else table.current.requestFullscreen()
        }}>Toggle full screen</button>}
      </div>
    </details>
    <div className="table-scroll" tabIndex={0} role="region" aria-label={label}><table aria-label={label}>
    <thead><tr>{fields.map(([key, name]) => <th scope="col" key={key}
      aria-sort={sort?.key === key ? (sort.ascending ? 'ascending' : 'descending') : undefined}>
      <button onClick={() => toggleSort(key)}>{name}{sort?.key === key ? (sort.ascending ? ' ↑' : ' ↓') : ''}</button>
    </th>)}</tr></thead>
    <tbody>{values.map((row, index) => <tr key={index}>{fields.map(([key, , format]) =>
      <td key={key} className={highlight?.(row, key) ? 'best-price' : undefined}>
        {row[key] == null ? '—' : format ? format(row[key]) : String(row[key])}
      </td>)}</tr>)}</tbody>
    </table></div>
    {!values.length && <Notice>No rows match your search.</Notice>}
  </div>
}

export function Chart({ figure, config, label }) {
  const host = useRef(null)
  const [visible, show] = useState(false)
  const hasData = Boolean(figure.data?.length)
  useEffect(() => {
    if (!host.current || visible) return
    const observer = new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting)) {
        show(true)
        observer.disconnect()
      }
    }, { rootMargin: '160px' })
    observer.observe(host.current)
    return () => observer.disconnect()
  }, [hasData, visible])
  if (!hasData) return null
  return <div className="chart-card" ref={host} style={{ minHeight: figure.layout?.height ?? 320 }}>
    {visible && <Suspense fallback={<Notice>Loading chart…</Notice>}>
      <Plot figure={figure} config={config} label={label} />
    </Suspense>}
  </div>
}

export const series = (x, y, name, index = 0, type = 'scatter') => ({
  x, y, name, type, mode: type === 'scatter' ? 'lines' : undefined,
  line: { color: colors[index % colors.length] }, marker: { color: colors[index % colors.length] },
})

export function chart(data, { x, y, height = 330, ...layout } = {}) {
  return { data, layout: { height, margin: { l: 55, r: 20, t: 24, b: 52 },
    xaxis: { title: x, automargin: true }, yaxis: { title: y, automargin: true },
    legend: { orientation: 'h' }, ...layout } }
}
