import { useState } from 'react'
import { Choices, DataState, DataTable, Filters, PageTitle, Select, Tabs } from '../components'
import { byNumber, fixed, newestFirst, useRows } from '../snapshots'

const columns = [
  'Team', ['WINS', 'W'], ['LOSSES', 'L'], ['WinPCT', 'Win%', v => fixed(v, 3)], ['HOME', 'Home'],
  ['ROAD', 'Away'], ['L10', 'Last 10'], ['strCurrentStreak', 'Streak'], ['PlayoffRank', 'Seed'],
  'Rank', ['ConferenceGamesBack', 'GB (Conf)'], ['DivisionGamesBack', 'GB (Div)'],
]

export default function Standings({ catalog }) {
  const seasons = newestFirst(catalog)
  const [season, setSeason] = useState(seasons[0])
  const [view, setView] = useState('Conference')
  const result = useRows(catalog, `standings/${season}.json`)
  const rows = result.rows.map(row => ({ ...row, Team: [row.TeamCity, row.TeamName].filter(Boolean).join(' ') }))
    .sort(byNumber(result.rows[0]?.PlayoffRank == null ? 'Rank' : 'PlayoffRank', true))
  const source = catalog.sources?.[`standings/${season}.json`]
  const conferences = [['East', 'Eastern Conference'], ['West', 'Western Conference']]
  const divisions = [...new Set(rows.map(row => row.Division).filter(Boolean))].sort((a, b) => {
    const conf = division => rows.find(row => row.Division === division)?.Conference ?? ''
    return conf(a).localeCompare(conf(b)) || a.localeCompare(b)
  })
  return <>
    <PageTitle title="Standings">NBA standings by conference or division.</PageTitle>
    <Filters>
      <Select label="Season" value={season} onChange={setSeason} options={seasons} />
      <Choices label="View" value={view} onChange={setView} options={['Conference', 'Division']} />
    </Filters>
    {source && <p className="muted">{source}.</p>}
    <DataState result={result} empty={!rows.length && `Standings unavailable for ${season}.`}>
      {view === 'Conference' ? <Tabs items={conferences.map(([value, label]) => [label,
        <DataTable label={label} rows={rows.filter(row => !row.Conference || row.Conference.includes(value))} columns={columns} />])} />
        : <div className="stack">{divisions.map(division => <section key={division}><h2>{division}</h2>
          <DataTable label={division} rows={rows.filter(row => row.Division === division)} columns={columns} />
        </section>)}</div>}
    </DataState>
  </>
}
