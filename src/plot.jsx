import { useEffect, useRef, useState } from 'react'
import Plotly from 'plotly.js-dist-min'

// Plotly's Python serializer stores some numeric arrays as typed base64 values.
const arrayTypes = { i1: Int8Array, u1: Uint8Array, i2: Int16Array, u2: Uint16Array,
  i4: Int32Array, u4: Uint32Array, f4: Float32Array, f8: Float64Array }

function plotValue(value) {
  if (!value || typeof value !== 'object') return value
  if (Array.isArray(value)) return value.map(plotValue)
  const ArrayType = arrayTypes[value.dtype]
  if (ArrayType && typeof value.bdata === 'string') {
    const values = Array.from(new ArrayType(Uint8Array.from(atob(value.bdata), c => c.charCodeAt(0)).buffer))
    if (!value.shape) return values
    return value.shape.split(',').map(Number).reduceRight((items, size) =>
      Array.from({ length: items.length / size }, (_, i) => items.slice(i * size, (i + 1) * size)), values)[0]
  }
  return Object.fromEntries(Object.entries(value).map(([key, child]) => [key, plotValue(child)]))
}

export default function Plot({ figure, config, label }) {
  const host = useRef(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    const element = host.current
    if (!element) return
    let active = true
    const draw = () => {
      const style = getComputedStyle(element)
      const ink = style.getPropertyValue('--ink').trim()
      const border = style.getPropertyValue('--border').trim()
      const { data, layout } = plotValue(figure)
      const axes = { gridcolor: border, zerolinecolor: border, linecolor: border }
      Plotly.react(element, data, {
        ...layout, xaxis: { ...axes, ...layout?.xaxis }, yaxis: { ...axes, ...layout?.yaxis },
        autosize: true, paper_bgcolor: 'transparent', plot_bgcolor: 'transparent',
        font: { ...layout?.font, color: ink },
      }, { responsive: true, displaylogo: false, ...config }).catch(() => {
        if (active) setFailed(true)
      })
    }
    draw()
    const observer = new MutationObserver(draw)
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
    return () => { active = false; observer.disconnect(); Plotly.purge(element) }
  }, [figure, config])
  return failed ? <p role="alert">This chart could not be displayed.</p> : <div ref={host} role="group" aria-label={label || 'Chart'} />
}
