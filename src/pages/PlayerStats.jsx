import { useState } from 'react'
import { Chart, Check, DataState, DataTable, Field, Filters, Metrics, Notice, PageTitle, Range, Select, Tabs, chart, series } from '../components'
import { decorateLog, logColumns, rateOver, sortedPlayers, summaryStats } from '../player-data'
import { byNumber, fixed, hasPlayerLogs, mean, newestFirst, number, percent, signed, std, useRows } from '../snapshots'

const gameCounts = { 'Last 5': 5, 'Last 10': 10, 'Last 20': 20, 'Full Season': undefined }
const referenceLine = average => average == null ? [] : [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: average,
  y1: average, line: { dash: 'dot', color: '#148453' } }]

function Trends({ games }) {
  const [stat, setStat] = useState('PTS')
  const [window, setWindow] = useState(5)
  const y = games.map(game => game[stat])
  const x = games.map(game => game.GAME_DATE)
  return <>
    <Filters><Select label="Stat" value={stat} onChange={setStat} options={['PTS', 'REB', 'AST', 'FG3M', 'PRA', 'MIN', 'PLUS_MINUS']} />
      <Range label="Rolling window" value={window} onChange={setWindow} min={3} max={15} /></Filters>
    {y.some(value => number(value) !== null) ? <>
      <Chart label="Player rolling trends" figure={chart([
        { ...series(x, y, 'Per game', 0, 'bar'), opacity: .5 },
        series(x, y.map((_, i) => mean(y.slice(Math.max(0, i + 1 - window), i + 1))), `${window}-game average`, 1),
      ], { x: 'Date', y: stat, shapes: referenceLine(mean(y)) })} />
      <Chart label="Stat distribution" figure={chart([{ type: 'histogram', x: y.filter(v => v != null), nbinsx: 15 }],
        { x: stat, y: 'Games', height: 285, showlegend: false })} />
    </> : <Notice>No {stat} data for this player.</Notice>}
  </>
}

function Splits({ games }) {
  const [stat, setStat] = useState('PTS')
  const rows = [
    ['Home', game => game.IS_HOME], ['Away', game => !game.IS_HOME], ['B2B', game => game.IS_B2B],
    ['Rest', game => !game.IS_B2B], ['Win', game => game.WL === 'W'], ['Loss', game => game.WL === 'L'],
  ].map(([Split, test]) => {
    const values = games.filter(test).map(game => number(game[stat])).filter(value => value !== null)
    return { Split, Games: values.length, Avg: mean(values), Std: std(values, true),
      Max: values.length ? Math.max(...values) : null, Min: values.length ? Math.min(...values) : null }
  }).filter(row => row.Games)
  return <>
    <Filters><Select label="Stat" value={stat} onChange={setStat} options={['PTS', 'REB', 'AST', 'FG3M', 'PLUS_MINUS']} /></Filters>
    {rows.length > 0 && <Chart label="Home, away, rest, and result splits"
      figure={chart([series(rows.map(row => row.Split), rows.map(row => row.Avg), stat, 0, 'bar')],
        { y: stat, height: 285, shapes: referenceLine(mean(games.map(game => game[stat]))) })} />}
    <DataTable label="Player splits" rows={rows} columns={['Split', 'Games', ...['Avg', 'Std', 'Max', 'Min'].map(key => [key, key, fixed])]} />
  </>
}

function Props({ games }) {
  const [stat, setStat] = useState('PTS')
  const average = mean(games.map(game => game[stat]))
  const rows = average === null ? [] : Array.from({ length: 9 }, (_, i) => Number((average + i - 4).toFixed(1)))
    .filter(line => line >= 0).map(line => {
      const rate = rateOver(games, stat, line)
      return { Line: line, 'Over Rate (season)': rate, 'Over Rate (L10)': rateOver(games.slice(-10), stat, line), 'Edge vs 50/50': rate - .5 }
    })
  return <><h3>Historical performance vs common prop lines</h3>
    <Filters><Select label="Stat" value={stat} onChange={setStat} options={['PTS', 'REB', 'AST', 'FG3M', 'PRA', 'STL_BLK']} /></Filters>
    <DataTable label="Prop research" rows={rows} columns={['Line', ['Over Rate (season)', 'Over Rate (season)', percent],
      ['Over Rate (L10)', 'Over Rate (L10)', percent], ['Edge vs 50/50', 'Edge vs 50/50', v => `${signed(v * 100, 0)}%`]]} />
  </>
}

const ratingLabels = { 'USG%': 'Usage %', 'TO%': 'Turnover %', 'TS%': 'True Shooting %', 'eFG%': 'Effective FG %',
  'P+R+A': 'Pts+Reb+Ast', PpG: 'Points/G', RpG: 'Rebounds/G', ApG: 'Assists/G', SpG: 'Steals/G',
  BpG: 'Blocks/G', TOpG: 'TO/G', ORtg: 'Off Rating', DRtg: 'Def Rating', MpG: 'Min/G', GP: 'Games', 'FT%': 'FT %', '3P%': '3P %' }

function External({ catalog, season, player }) {
  const result = useRows(catalog, `nbastuffer-players/${season}.json`)
  const [sort, setSort] = useState('PpG')
  const nameKey = ['NAME', 'PLAYER', 'name'].find(key => key in (result.rows[0] ?? {}))
  const playerName = player.full_name.toLowerCase()
  const rating = result.rows.find(row => String(row[nameKey]).toLowerCase() === playerName) ??
    result.rows.find(row => String(row[nameKey]).toLowerCase().includes(player.last_name.toLowerCase()))
  const options = ['PpG', 'P+R+A', 'USG%', 'TS%', 'eFG%', 'ORtg', 'DRtg', 'ApG', 'RpG']
    .filter(key => key in (result.rows[0] ?? {}))
  return <DataState result={result} empty={!result.rows.length && `No nbastuffer player data for ${season}.`}>
    {rating ? <><h3>nbastuffer: {rating[nameKey]}</h3><Metrics items={Object.entries(ratingLabels)
      .filter(([key]) => key in rating).map(([key, label]) => [label, fixed(rating[key], key.includes('%') ? 3 : 1)])} /></>
      : <Notice>No nbastuffer data for {player.full_name} in {season}.</Notice>}
    <h3>League leaderboard (nbastuffer)</h3>
    {options.length > 0 && <Filters><Select label="Sort by" value={options.includes(sort) ? sort : options[0]} onChange={setSort} options={options} /></Filters>}
    <DataTable label="nbastuffer player leaderboard" rows={[...result.rows].sort(byNumber(options.includes(sort) ? sort : options[0])).slice(0, 50)}
      columns={[nameKey ?? 'NAME', 'TEAM', 'POS', 'GP', 'MpG', 'PpG', 'RpG', 'ApG', 'USG%', 'TO%', 'TS%', 'eFG%', 'P+R+A', 'ORtg', 'DRtg']} />
  </DataState>
}

function Comparison({ catalog, season, player, other, games }) {
  const result = useRows(catalog, `players/${season}/${other.id}.json`)
  const comparison = decorateLog(result.rows)
  return <section><hr /><h2>Comparison: {player.full_name} vs {other.full_name}</h2>
    <DataState result={result} empty={!comparison.length && `No game log for ${other.full_name} in ${season}.`}>
      <DataTable label="Player comparison" rows={summaryStats.map(stat => ({ Stat: stat,
        [player.full_name]: fixed(mean(games.map(game => game[stat]))), [other.full_name]: fixed(mean(comparison.map(game => game[stat]))) }))} />
    </DataState>
  </section>
}

export default function PlayerStats({ catalog }) {
  const seasons = newestFirst(catalog)
  const [season, setSeason] = useState(() => seasons.find(value => hasPlayerLogs(catalog, value)) ?? seasons[0])
  const [query, setQuery] = useState('')
  const [selected, setSelected] = useState('')
  const [length, setLength] = useState('Last 5')
  const [compare, setCompare] = useState(false)
  const [comparison, setComparison] = useState('')
  const players = useRows(catalog, 'active-players.json')
  const matching = sortedPlayers(players.rows, query)
  const player = matching.find(row => String(row.id) === selected) ??
    matching.find(row => catalog.inventory.has(`players/${season}/${row.id}.json`)) ?? matching[0]
  const others = sortedPlayers(players.rows).filter(row => row.id !== player?.id)
  const other = others.find(row => String(row.id) === comparison) ?? others[0]
  const result = useRows(catalog, player ? `players/${season}/${player.id}.json` : null)
  const games = decorateLog(result.rows)
  const playerOptions = rows => rows.map(row => ({ value: String(row.id), label: row.full_name }))
  return <>
    <PageTitle title="Player Stats">Player game logs, rolling averages, splits, and comparisons.</PageTitle>
    <Filters>
      <Field label="Search Player" value={query} onChange={setQuery} placeholder="e.g. LeBron James" />
      <Select label="Select Player" value={player?.id ?? ''} onChange={setSelected} options={playerOptions(matching)} disabled={!matching.length} />
      <Select label="Season" value={season} onChange={setSeason} options={seasons} />
      <Select label="Game Log Length" value={length} onChange={setLength} options={Object.keys(gameCounts)} />
      <Check label="Compare Players" value={compare} onChange={setCompare} />
      {compare && <Select label="Compare With" value={other?.id ?? ''} onChange={setComparison} options={playerOptions(others)} />}
    </Filters>
    {season !== catalog.currentSeason && !hasPlayerLogs(catalog, catalog.currentSeason) &&
      <Notice>Showing {season} game logs. The local snapshot has no game logs for {catalog.currentSeason}.</Notice>}
    <DataState result={{ loading: players.loading || result.loading, error: players.error || result.error }}
      empty={!player ? 'No matching player.' : !games.length && `No game log data for ${player.full_name} in ${season}.`}>
      {player && games.length > 0 && <>
        <h2>{player.full_name}</h2><p className="muted">{season} · {games.length} games played</p>
        <Metrics items={summaryStats.map(stat => {
          const average = mean(games.map(game => game[stat]))
          const recent = mean(games.slice(-5).map(game => game[stat]))
          return [`${stat} (season avg)`, fixed(average), average !== null && recent !== null ? `${signed(recent - average)} (L5)` : null]
        })} />
        <Tabs items={[
          ['Game Log', <DataTable label="Game log" rows={[...games].reverse().slice(0, gameCounts[length])} columns={logColumns} />],
          ['Trends', <Trends games={games} />], ['Splits', <Splits games={games} />], ['Prop Research', <Props games={games} />],
          ['nbastuffer', <External catalog={catalog} season={season} player={player} />],
        ]} />
        {compare && other && <Comparison catalog={catalog} season={season} player={player} other={other} games={games} />}
      </>}
    </DataState>
  </>
}
