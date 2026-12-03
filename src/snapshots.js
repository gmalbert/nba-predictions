import { useEffect, useMemo, useState } from 'react'

const pending = new Map()

function readSnapshot(name) {
  const cached = pending.get(name)
  const request = cached ?? fetch(`/data/${name}`).then(response => {
    if (!response.ok) throw new Error(`Could not load ${name} (${response.status}).`)
    return response.json()
  })
  if (cached) pending.delete(name)
  pending.set(name, request)
  if (pending.size > 64) pending.delete(pending.keys().next().value)
  if (!cached) request.catch(() => { if (pending.get(name) === request) pending.delete(name) })
  return request
}

export function useSnapshot(catalog, name) {
  const available = !catalog || catalog.inventory.has(name)
  const [result, setResult] = useState(null)
  useEffect(() => {
    if (!name || !available) return
    let active = true
    readSnapshot(name).then(
      data => { if (active) setResult({ name, data }) },
      error => { if (active) setResult({ name, error }) },
    )
    return () => { active = false }
  }, [available, name])
  if (!name || !available) return { data: null, loading: false, error: null }
  return result?.name === name ? { ...result, loading: false } : { loading: true }
}

export function rowsOf(frame) {
  return frame?.data?.map(values => Object.fromEntries(frame.columns.map((name, index) => [name, values[index]]))) ?? []
}

export function useRows(catalog, name) {
  const result = useSnapshot(catalog, name)
  const rows = useMemo(() => rowsOf(result.data), [result.data])
  return { ...result, rows }
}

const nbaCalendar = new Intl.DateTimeFormat('en-CA', {
  timeZone: 'America/New_York', year: 'numeric', month: '2-digit', day: '2-digit',
})
export function nbaToday() {
  const parts = Object.fromEntries(nbaCalendar.formatToParts(new Date()).map(({ type, value }) => [type, value]))
  return `${parts.year}-${parts.month}-${parts.day}`
}
export const describeDate = date => new Intl.DateTimeFormat('en-US', {
  timeZone: 'UTC', dateStyle: 'full',
}).format(new Date(`${date}T00:00:00Z`))
export function dayOf(date) {
  if (date == null) return null
  const value = new Date(date)
  return Number.isNaN(value.getTime()) ? null : value.toISOString().slice(0, 10)
}
export const newestFirst = catalog => [...catalog.seasons].reverse()
export const hasPlayerLogs = (catalog, season) => catalog.files.some(name => name.startsWith(`players/${season}/`))
export function latestSlate(catalog, today) {
  const dates = catalog.files.filter(name => /^games\/\d{4}-\d{2}-\d{2}\.json$/.test(name))
    .map(name => name.slice(6, -5))
  return dates.filter(date => date <= today).sort().at(-1) ?? today
}

export function number(value) {
  return value != null && value !== '' && Number.isFinite(Number(value)) ? Number(value) : null
}

export function mean(values) {
  const valid = values.map(number).filter(value => value !== null)
  return valid.length ? valid.reduce((total, value) => total + value, 0) / valid.length : null
}

export function std(values, sample = false) {
  const valid = values.map(number).filter(value => value !== null)
  if (valid.length <= Number(sample)) return null
  const average = mean(valid)
  return Math.sqrt(valid.reduce((total, value) => total + (value - average) ** 2, 0) / (valid.length - Number(sample)))
}

export const fixed = (value, digits = 1) => number(value)?.toFixed(digits) ?? '—'
export const percent = (value, digits = 0) => number(value) === null ? '—' : `${fixed(value * 100, digits)}%`
export const signed = (value, digits = 1) => number(value) === null ? '—' : `${value >= 0 ? '+' : ''}${fixed(value, digits)}`
export const byNumber = (key, ascending = false) => (a, b) => {
  const left = number(a[key])
  const right = number(b[key])
  if (left === null) return right === null ? 0 : 1
  if (right === null) return -1
  return (ascending ? 1 : -1) * (left - right)
}
