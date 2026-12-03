import { useState } from 'react'
import { DataState, DataTable, Details, Field, Filters, Metrics, Notice, PageTitle, Range, Select, Tabs } from '../components'
import { decorateLog, logColumns, normalOver, propColumn, propStats, rateOver, sortedPlayers } from '../player-data'
import { byNumber, fixed, hasPlayerLogs, mean, newestFirst, number, percent, signed, useRows, useSnapshot } from '../snapshots'

const statLabels = { PTS: 'Points', REB: 'Rebounds', AST: 'Assists', FG3M: '3-Pointers' }
const extras = { PTS: ['FG3M', 'FG_PCT'], REB: ['OREB', 'DREB'], AST: ['TOV', 'AST_TOV'], FG3M: ['PTS'] }
const extrasLabels = { FG3M: '3PM', FG_PCT: 'FG%', AST_TOV: 'AST/TOV' }
const playerCols = [['PLAYER_NAME', 'Player'], ['TEAM_ABBREVIATION', 'Team'], 'GP']

function TopPicks({ result }) {
  const [stat, setStat] = useState('PTS')
  const [minGames, setMinGames] = useState(20)
  const [count, setCount] = useState(25)
  const [sort, setSort] = useState('Season Avg')
  const rows = result.rows.filter(row => row.GP >= minGames && number(row[stat]) !== null).map(row => {
    const suggested = Math.round(row[stat] * 1.8) / 2
    const ratio = suggested > 0 ? row[stat] / suggested : 1
    return { ...row, Suggested: suggested, Tier: ratio >= 1.2 ? 'ELITE' : ratio >= 1.12 ? 'STRONG' : ratio >= 1.05 ? 'GOOD' : 'LEAN' }
  }).sort(byNumber({ 'Season Avg': stat, Consistency: 'W_PCT', GP: 'GP' }[sort]))
    .slice(0, count).map((row, i) => ({ '#': i + 1, ...row }))
  return <>
    <h2>Top Player Prop Recommendations</h2>
    <Filters>
      <Select label="Prop Type" value={stat} onChange={setStat} options={Object.keys(statLabels)} />
      <Range label="Min Games Played" min={10} max={50} value={minGames} onChange={setMinGames} />
      <Range label="Players to show" min={10} max={50} value={count} onChange={setCount} />
      <Select label="Sort By" value={sort} onChange={setSort} options={['Season Avg', 'Consistency', 'GP']} />
    </Filters>
    <DataState result={result} empty={!result.rows.length && 'League stats are unavailable for this season.'}>
      {rows.length > 0 && <Metrics items={['Elite', 'Strong', 'Good'].map(tier =>
        [tier, rows.filter(row => row.Tier === tier.toUpperCase()).length])} />}
      <DataTable label="Top prop picks" rows={rows} empty={`No players with at least ${minGames} games.`}
        columns={['#', ...playerCols, [stat, statLabels[stat], fixed], ['Suggested', 'Sug. Line', fixed], 'Tier',
          ...extras[stat].filter(key => key !== 'AST_TOV').map(key => [key, extrasLabels[key] ?? key, fixed])]} />
      <Details title="How to use this table"><p>Suggested lines use 90% of the season average, rounded to the nearest half point.
        Tiers reflect how far the season average is above that suggested line. Check DraftKings for its current lines.</p></Details>
    </DataState>
  </>
}

function Leaders({ result, stat, season }) {
  const label = statLabels[stat]
  const rows = [...result.rows].sort(byNumber(stat)).slice(0, 30).map((row, i) => ({ '#': i + 1, ...row }))
  return <><h2>{season} Season Leaders · {label}</h2>
    <DataState result={result}>
      <DataTable label={`${label} leaders`} rows={rows} empty="League stats not available."
        columns={['#', ...playerCols, 'MIN', [stat, `${label} Per Game`, fixed],
          ...extras[stat].map(key => [key, extrasLabels[key] ?? key, fixed])]} />
    </DataState>
  </>
}

function PlayerSelect({ catalog, requireQuery = false, label, footer, children }) {
  const [query, setQuery] = useState('')
  const [selected, setSelected] = useState('')
  const people = useRows(catalog, 'active-players.json')
  const matches = requireQuery && !query.trim() ? [] : sortedPlayers(people.rows, query)
  const player = matches.find(row => String(row.id) === selected) ?? matches[0]
  return <><Filters>
    <Field label={label} value={query} onChange={setQuery} placeholder="e.g. LeBron James" />
    <Select label="Select Player" value={player?.id ?? ''} onChange={setSelected} disabled={!matches.length}
      options={matches.map(row => ({ value: String(row.id), label: row.full_name }))} />
    {footer}
  </Filters>
    <DataState result={people} empty={!player && (!query.trim() && requireQuery ? 'Search for a player to get started.' : 'No players match your search.')}>
      {player && children(player)}
    </DataState>
    {!player && requireQuery && <Details title="How to Use This Tool">
      <p>Search for a player, choose a stat category, and enter the current DraftKings line to see the model’s recommendation.</p>
    </Details>}
  </>
}

const secondary = { PTS: 'FG3M', REB: 'FG3M', AST: 'TOV', '3PM': 'PTS', PRA: 'MIN', STL: 'AST', BLK: 'REB', 'STL+BLK': 'MIN' }

function PropResult({ catalog, season, player, stat, line, setLine }) {
  const logs = useRows(catalog, `players/${season}/${player.id}.json`)
  const params = useSnapshot(catalog, season === catalog.currentSeason ? 'prop-distributions.json' : `prop-distributions/${season}.json`)
  const games = decorateLog(logs.rows)
  const column = propColumn(stat)
  const sample = games.slice(-10)
  const valid = number(line) !== null && Number(line) >= .5 && Number(line) <= 200
  const hits = sample.filter(game => game[column] != null && game[column] > Number(line)).length
  const model = params.data?.[player.id]?.[stat]
  const over = valid && model ? normalOver(Number(line), model) : (hits + 1) / (sample.length + 2)
  const confidence = Math.max(over, 1 - over)
  const recommendation = over >= .5 ? 'MORE' : 'LESS'
  const tier = confidence >= .65 ? 'ELITE' : confidence >= .60 ? 'STRONG' : confidence >= .55 ? 'GOOD' : 'LEAN'
  const extraStat = secondary[stat] ?? 'MIN'
  return <>
    <Filters><Field label={`DraftKings Pick 6 Line for ${stat}`} value={line} onChange={setLine} type="number" min={.5} max={200} step={.5} /></Filters>
    <DataState result={{ loading: logs.loading || params.loading, error: logs.error }}
      empty={!games.length ? `No game log data for ${player.full_name} in ${season}.`
        : !games.some(game => number(game[column]) !== null) ? `No ${stat} data available for this player.`
          : !valid && 'Enter a line between 0.5 and 200.'}>
      <div className="card bet prop-result">
        <h2>{player.full_name}</h2>
        <p>{stat} · DraftKings line {fixed(line)}</p>
        <h3>{recommendation} · {tier}</h3>
        <p>Confidence: <strong>{percent(confidence, 1)}</strong> · {model ? 'Statistical model' : 'Historical estimate'}</p>
        <small>Historical: {sample.length} games ({hits} over, {sample.length - hits} under)</small>
      </div>
      <h3>Performance Analysis</h3>
      <Metrics items={[[3, 'Last 3 Games Avg'], [5, 'Last 5 Games Avg'], [10, 'Last 10 Games Avg'],
        [games.length, 'Season Average']].map(([count, label]) => {
        const average = mean(games.slice(-count).map(game => game[column]))
        return [label, fixed(average), average !== null ? `${signed(average - line)} vs line` : null]
      })} />
      <h3>Recent Game Log</h3>
      <DataTable label="Recent prop results" rows={[...sample].reverse().map(game => ({ ...game,
        Result: game[column] == null ? null : game[column] > line ? 'OVER' : 'UNDER',
      }))} columns={[[ 'GAME_DATE', 'Date' ], ['MATCHUP', 'Opponent'], [column, stat],
        ...(extraStat !== column ? [[extraStat, extrasLabels[extraStat] ?? extraStat]] : []), 'Result']} />
      <h3>Hit Rate Analysis</h3>
      <Metrics items={[3, 5, 10].map(count => {
        const rows = sample.slice(-count)
        const rate = rateOver(rows, column, line)
        return [`Last ${count} Games`, `${Math.round(rate * rows.length)}/${rows.length} Over`, `${percent(rate)} hit rate`]
      })} />
      <Details title="How This Works">
        <p>The model uses the last 10 games to estimate the average and up to 20 games to estimate variation.
          It applies the default home-game adjustment to the average.</p>
        <p>Confidence tiers are Elite (65% and up), Strong (60–65%), Good (55–60%), and Lean (below 55%).</p>
      </Details>
    </DataState>
  </>
}

function Calculator({ catalog, season }) {
  const [stat, setStat] = useState('PTS')
  const [line, setLine] = useState('20.5')
  return <><h2>DraftKings Pick 6 · Line Comparison</h2>
    <PlayerSelect catalog={catalog} requireQuery label="Search for a player" footer={
      <Select label="Stat Category" value={stat} onChange={setStat} options={propStats} />
    }>{player => <PropResult catalog={catalog} season={season} player={player} stat={stat} line={line} setLine={setLine} />}</PlayerSelect>
  </>
}

function CurrentPlayer({ catalog, season, player }) {
  const logs = useRows(catalog, `players/${season}/${player.id}.json`)
  const games = decorateLog(logs.rows).reverse()
  return <DataState result={logs} empty={!games.length && `No game log data for ${player.full_name} in ${season}.`}>
    <h3>{season} Season · {player.full_name}</h3><p className="muted">{games.length} games played this season</p>
    <Metrics items={['PTS', 'REB', 'AST', 'FG3M', 'STL', 'BLK'].map(stat => [stat, fixed(mean(games.map(game => game[stat])))])} />
    <DataTable label="Player season game log" rows={games}
      columns={logColumns.filter(([key]) => !['FG_PCT', 'FT_PCT', 'PLUS_MINUS'].includes(key))} />
  </DataState>
}

export default function Pick6({ catalog }) {
  const seasons = newestFirst(catalog)
  const [season, setSeason] = useState(() => seasons.find(value => hasPlayerLogs(catalog, value) &&
    catalog.inventory.has(`player-stats/${value}.json`)) ?? catalog.currentSeason)
  const league = useRows(catalog, `player-stats/${season}.json`)
  return <>
    <PageTitle title="DraftKings Pick 6 - NBA">Compare player props with model projections or look up a player’s recent stats.</PageTitle>
    <Filters><Select label="Season" value={season} onChange={setSeason} options={seasons} /></Filters>
    {season !== catalog.currentSeason && <Notice>Historical analysis using {season} stats and game logs. Today’s DraftKings lines are separate.</Notice>}
    <Tabs items={[
      ['Top Picks', <TopPicks result={league} />], ['DK Pick 6 Calculator', <Calculator catalog={catalog} season={season} />],
      ...[['Top Scorers', 'PTS'], ['Top Rebounders', 'REB'], ['Assists Leaders', 'AST']].map(([label, stat]) =>
        [label, <Leaders result={league} stat={stat} season={season} />]),
      ['Player Search', <><h2>Search Individual Player Stats</h2>
        <PlayerSelect catalog={catalog} label="Search for a player (type to filter)">
          {player => <CurrentPlayer catalog={catalog} season={season} player={player} />}
        </PlayerSelect></>],
    ]} />
  </>
}
