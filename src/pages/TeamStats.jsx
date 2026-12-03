import { useState } from 'react'
import { Chart, Check, Choices, DataState, DataTable, Filters, Notice, PageTitle, Select, Tabs, chart, colors, series } from '../components'
import { byNumber, fixed, mean, newestFirst, number, useRows } from '../snapshots'

const rankingGroups = [
  ['Offense', ['PTS', 'FGM', 'FGA', 'FG_PCT', 'FTM', 'FTA', 'AST']],
  ['Defense', ['OPP_PTS', 'OPP_FGM', 'OPP_FGA', 'OPP_FG_PCT', 'STL', 'BLK', 'TOV'], true],
  ['Three Point', ['FG3_PCT', 'FG3M', 'FG3A']],
  ['Rebounding', ['REB', 'OREB', 'DREB']],
  ['Misc', ['PLUS_MINUS', 'W', 'L', 'W_PCT']],
]
const labels = { TEAM_NAME: 'Team', PTS: 'Pts', FG_PCT: 'FG%', AST: 'Ast', OPP_PTS: 'Opp Pts', OPP_FGM: 'Opp FGM',
  OPP_FGA: 'Opp FGA', OPP_FG_PCT: 'Opp FG%', STL: 'Stl', BLK: 'Blk', TOV: 'Tov',
  FG3M: '3PM', FG3A: '3PA', FG3_PCT: '3P%', OREB: 'OReb', DREB: 'DReb', REB: 'Reb', PLUS_MINUS: '+/-', W_PCT: 'Win%',
  E_OFF_RATING: 'Off Rtg', E_DEF_RATING: 'Def Rtg', E_NET_RATING: 'Net Rtg', E_PACE: 'Pace', E_AST_RATIO: 'Ast Ratio' }
const advancedKeys = ['E_OFF_RATING', 'E_DEF_RATING', 'E_PACE', 'E_AST_RATIO', 'E_NET_RATING']
const labeled = keys => keys.map(key => [key, labels[key] ?? key, value => {
  const n = number(value)
  return n === null ? value : Number(n.toFixed(3))
}])

function Rankings({ catalog, season }) {
  const stats = useRows(catalog, `team-stats/${season}.json`)
  const estimated = useRows(catalog, `team-metrics/${season}.json`)
  const { rows: teams } = useRows(catalog, 'teams.json')
  const names = Object.fromEntries(teams.map(team => [team.id, team.full_name]))
  return <DataState result={stats} empty={!stats.rows.length && `No team stats data for ${season}.`}>
    <h2>League Rankings · {season}</h2>
    {catalog.sources?.[`team-stats/${season}.json`] && <p className="muted">{catalog.sources[`team-stats/${season}.json`]}.</p>}
    <Tabs items={rankingGroups.map(([label, keys, ascending]) => {
      const available = keys.filter(key => key in (stats.rows[0] ?? {}))
      const sort = available[0] === keys[0] ? keys[0] : available.at(-1)
      const display = label === 'Three Point' ? ['FG3M', 'FG3A', 'FG3_PCT'] :
        label === 'Rebounding' ? ['OREB', 'DREB', 'REB'] : keys
      return [label, <DataTable label={`${label} rankings`} columns={labeled(['TEAM_NAME', ...display])}
        rows={[...stats.rows].sort(byNumber(sort, ascending))} />]
    })} />
    {estimated.error ? <Notice tone="error">{estimated.error.message}</Notice> : estimated.rows.length > 0 && <>
      <hr /><h2>Advanced Estimated Metrics</h2>
      {catalog.sources?.[`team-metrics/${season}.json`] && <p className="muted">{catalog.sources[`team-metrics/${season}.json`]}.</p>}
      <DataTable label="Advanced estimated metrics" columns={labeled(['TEAM_NAME', 'E_OFF_RATING', 'E_DEF_RATING', 'E_NET_RATING', 'E_PACE', 'E_AST_RATIO'])}
        rows={estimated.rows.map(row => ({ ...row, TEAM_NAME: names[row.TEAM_ID] ?? row.TEAM_NAME })).sort(byNumber('E_NET_RATING'))} />
    </>}
  </DataState>
}

function Trends({ catalog, season, teams, window }) {
  const [stat, setStat] = useState('PLUS_MINUS')
  const logs = useRows(catalog, teams.length ? `team-logs/${season}.json` : null)
  const traces = teams.flatMap((team, index) => {
    const games = logs.rows.filter(row => row.TEAM_ID === team.id)
      .sort((a, b) => a.GAME_DATE.localeCompare(b.GAME_DATE))
    const values = games.map(row => row[stat])
    return games.length && values.some(value => number(value) !== null) ? [series(
      games.map(row => String(row.GAME_DATE).slice(0, 10)),
      values.map((_, i) => mean(values.slice(Math.max(0, i + 1 - window), i + 1))), team.full_name, index,
    )] : []
  })
  return <>
    <h2>Rolling {window}-Game Trends · {season}</h2>
    {catalog.sources?.[`team-logs/${season}.json`] && <p className="muted">{catalog.sources[`team-logs/${season}.json`]}.</p>}
    <Filters><Select label="Stat to Plot" value={stat} onChange={setStat} options={['PLUS_MINUS', 'PTS', 'FG3_PCT', 'AST', 'REB', 'TOV']} /></Filters>
    <DataState result={logs} empty={!teams.length ? 'Select at least one team.' : !traces.length && 'No game log data for the selected teams.'}>
      <Chart label="Team rolling trends" figure={chart(traces, { x: 'Date', y: `${stat} (${window}-game avg)`, height: 420 })} />
    </DataState>
  </>
}

function Advanced({ catalog, season, teams }) {
  const [metric, setMetric] = useState('E_OFF_RATING')
  const stats = useRows(catalog, teams.length ? `team-metrics/${season}.json` : null)
  const options = advancedKeys.filter(key => key in (stats.rows[0] ?? {}))
  const metricKey = options.includes(metric) ? metric : options[0]
  const rows = teams.flatMap(team => {
    const row = stats.rows.find(item => item.TEAM_ID === team.id)
    return row ? [{ ...row, name: team.full_name }] : []
  })
  const radar = rows.map((row, index) => ({
    type: 'scatterpolar', r: [...options, options[0]].map(key => row[key]),
    theta: [...options, options[0]].map(key => labels[key]), fill: 'toself',
    name: row.name, line: { color: colors[index] }, opacity: .65,
  }))
  const bars = [...rows].sort(byNumber(metricKey)).map((row, index) =>
    series([row.name], [row[metricKey]], row.name, index, 'bar'))
  return <><h2>Advanced Metrics Comparison · {season}</h2>
    {catalog.sources?.[`team-metrics/${season}.json`] && <p className="muted">{catalog.sources[`team-metrics/${season}.json`]}.</p>}
    <DataState result={stats} empty={!teams.length ? 'Select at least one team.' : (!rows.length || !options.length) && 'Advanced metrics unavailable.'}>
      <Chart label="Advanced metrics radar" figure={chart(radar, { height: 425 })} />
      <Filters><Select label="Bar Chart Stat" value={metricKey} onChange={setMetric} options={options} /></Filters>
      <Chart label="Advanced team metric comparison" figure={chart(bars, { y: labels[metricKey], height: 345 })} />
    </DataState>
  </>
}

const splitOptions = [
  ['regular', 'Regular Season'], ['home', 'Home'], ['road', 'Road'], ['last5', 'Last 5'],
].map(([value, label]) => ({ value, label }))

function NbaStuffer({ catalog }) {
  const seasons = newestFirst(catalog)
  const [season, setSeason] = useState(seasons[0])
  const [split, setSplit] = useState('regular')
  const [sort, setSort] = useState('SAR')
  const [metric, setMetric] = useState('SAR')
  const stats = useRows(catalog, `nbastuffer-teams/${season}/${split}.json`)
  const keys = Object.keys(stats.rows[0] ?? {})
  const sortKeys = ['SAR', 'eDIFF', 'WIN%', 'eWIN%'].filter(key => keys.includes(key))
  const metricKeys = ['SAR', 'eDIFF', 'oEFF', 'dEFF', 'PACE', 'CONS', 'SoS', 'eWIN%'].filter(key => keys.includes(key))
  const selectedSort = sortKeys.includes(sort) ? sort : sortKeys[0]
  const selectedMetric = metricKeys.includes(metric) ? metric : metricKeys[0]
  const chartRows = [...stats.rows].sort(byNumber(selectedMetric))
  return <>
    <p className="muted">Schedule-adjusted rating, efficiency differential, and consistency from nbastuffer.com.</p>
    <Filters>
      <Select label="Season" value={season} onChange={setSeason} options={seasons} />
      <Select label="Split" value={split} onChange={setSplit} options={splitOptions} />
      {sortKeys.length > 0 && <Select label="Sort by" value={selectedSort} onChange={setSort} options={sortKeys} />}
    </Filters>
    <DataState result={stats} empty={!stats.rows.length && `No nbastuffer data for ${season} (${split}).`}>
      <DataTable label="nbastuffer team ratings" rows={[...stats.rows].sort(byNumber(selectedSort))}
        columns={['TEAM', 'CONF', 'GP', 'W', 'L', 'WIN%', 'PPG', 'oPPG', 'PACE', 'oEFF', 'dEFF', 'eDIFF', 'SoS', 'rSoS', 'SAR',
          'CONS', 'A4F', 'eWIN%', 'pWIN%', 'ACH', 'STRK']} />
      {metricKeys.length > 0 && <>
        <Filters><Select label="Chart Metric" value={selectedMetric} onChange={setMetric} options={metricKeys} /></Filters>
        <Chart label="nbastuffer team rating comparison" figure={chart([
          series(chartRows.map(row => row.TEAM), chartRows.map(row => number(row[selectedMetric])), selectedMetric, 0, 'bar'),
        ], { y: selectedMetric, height: 400, showlegend: false })} />
      </>}
    </DataState>
  </>
}

function Databallr({ catalog }) {
  const [sort, setSort] = useState('Net')
  const stats = useRows(catalog, 'databallr.json')
  const rows = stats.rows.filter(row => row.Team && row.Team !== 'AVG')
  const options = ['Net', 'ORTG', 'DRTG', 'NetEff'].filter(key => key in (rows[0] ?? {}))
  const selected = options.includes(sort) ? sort : options[0]
  const x = rows.map(row => number(row.ORTG))
  const y = rows.map(row => number(row.DRTG))
  return <>
    <p className="muted">Offensive and defensive ratings and efficiency from databallr.com for the current season.</p>
    <DataState result={stats} empty={!rows.length && 'No databallr team data available.'}>
      {options.length > 0 && <Filters><Select label="Sort by" value={selected} onChange={setSort} options={options} /></Filters>}
      <DataTable label="databallr team efficiency" rows={[...rows].sort(byNumber(selected, selected === 'DRTG'))}
        columns={['Team', 'ORTG', 'DRTG', 'Net', 'OFF', 'oTS', 'oTOV', 'ORB', 'DEF', 'dTS', 'dTOV', 'DRB', 'NetEff', 'NetPoss']} />
      {x.some(value => value !== null) && y.some(value => value !== null) && <Chart label="Offensive and defensive rating scatter plot"
        figure={chart([{ type: 'scatter', mode: 'markers+text', x, y, text: rows.map(row => row.Team), textposition: 'top center',
          marker: { color: rows.map(row => number(row.Net)), colorscale: 'RdYlGn', size: 9 } }],
          { x: 'ORTG', y: 'DRTG', height: 465, showlegend: false, shapes: [
            { type: 'line', x0: 0, x1: 1, xref: 'paper', y0: mean(y), y1: mean(y), line: { dash: 'dot', color: '#8496a9' } },
            { type: 'line', y0: 0, y1: 1, yref: 'paper', x0: mean(x), x1: mean(x), line: { dash: 'dot', color: '#8496a9' } },
          ] })} />}
    </DataState>
  </>
}

const views = ['League Rankings', 'Team Trends', 'Advanced Metrics', 'External Advanced']

export default function TeamStats({ catalog }) {
  const seasons = newestFirst(catalog)
  const [view, setView] = useState(views[0])
  const [season, setSeason] = useState(seasons[0])
  const [window, setWindow] = useState('10')
  const [selected, setSelected] = useState(null)
  const compare = view === views[1] || view === views[2]
  const data = useRows(catalog, compare ? 'teams.json' : null)
  const choices = [...data.rows].sort((a, b) => a.full_name.localeCompare(b.full_name))
  const ids = selected ?? choices.slice(0, 2).map(team => String(team.id))
  const teams = choices.filter(team => ids.includes(String(team.id)))
  return <>
    <PageTitle title="Team Stats">League rankings, team trends, and advanced metrics.</PageTitle>
    <Filters>
      <Choices label="View" value={view} onChange={setView} options={views} />
      {view !== views[3] && <Select label="Season" value={season} onChange={setSeason} options={seasons} />}
      {compare && <div className="field team-set"><span>Select Teams (up to 4)</span>
        <details><summary aria-label="Select Teams (up to 4)">{teams.map(team => team.full_name).join(', ') || 'Choose teams'}</summary>
          <div className="team-options">{choices.map(team => {
            const id = String(team.id)
            const checked = ids.includes(id)
            return <Check key={id} label={team.full_name} value={checked} disabled={!checked && ids.length >= 4}
              onChange={value => setSelected(value ? [...ids, id] : ids.filter(item => item !== id))} />
          })}</div>
        </details>
      </div>}
      {view === views[1] && <Select label="Rolling Window (games)" value={window} onChange={setWindow} options={['5', '10', '15', '20']} />}
    </Filters>
    {view === views[0] && <Rankings catalog={catalog} season={season} />}
    {compare && <DataState result={data}>
      {view === views[1] ? <Trends catalog={catalog} season={season} teams={teams} window={Number(window)} /> :
        <Advanced catalog={catalog} season={season} teams={teams} />}
    </DataState>}
    {view === views[3] && <><h2>External Advanced Metrics</h2><Tabs items={[
      ['nbastuffer Ratings', <NbaStuffer catalog={catalog} />], ['databallr Efficiency', <Databallr catalog={catalog} />],
    ]} /></>}
  </>
}
