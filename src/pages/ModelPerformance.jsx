import { useState } from 'react'
import { Chart, DataState, DataTable, Filters, Metric, Notice, PageTitle, Select } from '../components'
import { newestFirst, rowsOf, useSnapshot } from '../snapshots'

function Report({ nodes }) {
  return nodes.map((node, index) => {
    const { kind, text } = node
    if (kind === 'heading') return <h2 key={index}>{text.replace(/^\p{Extended_Pictographic}\uFE0F?\s*/u, '')}</h2>
    if (kind === 'caption') return <p key={index} className="muted">{text}</p>
    if (kind === 'markdown' && text === '---') return <hr key={index} />
    if (kind === 'markdown' && !node.html) return <p key={index}>{text}</p>
    if (kind === 'alert') return <Notice key={index} tone={node.tone}>{text}</Notice>
    if (kind === 'metric') return <Metric key={index} {...node} tone={node.delta_color === 'inverse' ? 'negative' : undefined} />
    if (kind === 'chart') return <Chart key={index} figure={node.figure} config={node.config} />
    if (kind === 'dataframe') return <DataTable key={index} rows={rowsOf(node.table)} label="Model results" />
    if (kind === 'columns') return <div className="report-columns" key={index}
      style={{ gridTemplateColumns: node.widths.map(value => `minmax(0,${value}fr)`).join(' ') }}>
      {node.columns.map((group, i) => <div key={i}><Report nodes={group} /></div>)}
    </div>
    // The old exports include an HTML footer. The React shell renders it once.
    return null
  })
}

export default function ModelPerformance({ catalog }) {
  const seasons = newestFirst(catalog)
  const [season, setSeason] = useState(seasons[0])
  const [model, setModel] = useState(catalog.models[0])
  const base = useSnapshot(catalog, `model/${season}/base.json`)
  const feature = useSnapshot(catalog, `model/${season}/${catalog.models.indexOf(model)}.json`)
  const result = { loading: base.loading || feature.loading, error: base.error || feature.error }
  const nodes = base.data ? [
    ...base.data.main.slice(2, base.data.insertAt),
    ...(feature.data ?? []), ...base.data.main.slice(base.data.insertAt),
  ] : []
  return <>
    <PageTitle title="Model Performance">Accuracy, calibration, and feature importance for the game outcome models.</PageTitle>
    <Filters>
      <Select label="Model" value={model} onChange={setModel} options={catalog.models} />
      <Select label="Evaluation Season" value={season} onChange={setSeason} options={seasons} />
    </Filters>
    <DataState result={result} empty={!nodes.length && `Model evaluation unavailable for ${season}.`}>
      <Report nodes={nodes} />
    </DataState>
  </>
}
