import { useState } from 'react'
import { Chart, Check, DataState, DataTable, Details, Field, Filters, Metrics, Notice, PageTitle, Select, chart, colors } from '../components'
import { Confidence, ProbabilityBar } from '../game-ui'
import { findOdds, market, matchup, modelSpread, summary, teamKey } from '../markets'
import { describeDate, fixed, latestSlate, nbaToday, number, percent, signed, useRows, useSnapshot } from '../snapshots'

function Bankroll({ games, odds, labels }) {
  const [bankroll, setBankroll] = useState('1000')
  const amount = number(bankroll)
  const valid = amount !== null && amount >= 100 && amount <= 1000000
  const bets = valid ? games.flatMap(game => market(game, findOdds(game, odds), null, labels).money
    .filter(bet => bet.ev > 0 && bet.fraction > 0)
    .map(bet => ({ ...bet, game: matchup(game), stake: Number((amount * bet.fraction).toFixed(2)) })))
    .sort((a, b) => b.ev - a.ev) : []
  const risk = bets.reduce((total, bet) => total + bet.stake, 0)
  const pnl = bets.reduce((total, bet) => total + bet.stake * bet.ev / 100, 0)
  return <Details title="Bankroll Manager">
    <Field label="Bankroll ($)" type="number" min={100} max={1000000} step={100} value={bankroll} onChange={setBankroll} />
    <p className="muted">Bet sizes use quarter Kelly. For entertainment only.</p>
    {valid ? <><DataTable rows={bets} label="Positive EV bets" empty="No positive-EV moneyline bets for this slate."
      columns={[[ 'game', 'Game' ], ['team', 'Pick'], ['price', 'Best ML', v => signed(v, 0)], ['book', 'Book'],
        ['probability', 'Win %', percent], ['ev', 'EV / $100', v => signed(v, 2)],
        ['fraction', 'Quarter Kelly', v => percent(v, 2)], ['stake', 'Bet ($)', v => fixed(v, 2)]]} />
      {bets.length > 0 && <Metrics items={[[ 'Positive EV Bets', bets.length ], ['Total Risk', `$${fixed(risk, 2)} (${percent(risk / amount, 1)})`],
        ['Expected Profit', `$${signed(pnl, 2)}`]]} />}</> : <Notice>Enter a bankroll between $100 and $1,000,000.</Notice>}
  </Details>
}

function Radar({ game, teams, estimated }) {
  const dimensions = ['Off Rating', 'Def Rating (inv)', 'Pace', '3PT%', 'Rebound%', 'AST Ratio']
  const data = ['home', 'away'].map((side, index) => {
    const id = game[`${side}_team_id`]
    const row = { ...teams.find(team => team.TEAM_ID === id), ...estimated.find(team => team.TEAM_ID === id) }
    const values = [row.OFF_RATING ?? row.E_OFF_RATING ?? 110, 120 - (row.DEF_RATING ?? row.E_DEF_RATING ?? 110),
      row.PACE ?? row.E_PACE ?? 100, 100 * (row.FG3_PCT ?? .35), 100 * (row.REB_PCT ?? row.E_REB_PCT ?? .5),
      row.AST_RATIO ?? row.E_AST_RATIO ?? 15]
    return { type: 'scatterpolar', r: [...values, values[0]], theta: [...dimensions, dimensions[0]],
      fill: 'toself', name: game[`${side}_team`], line: { color: colors[index] }, opacity: .6 }
  })
  return <Chart figure={chart(data, { height: 315, polar: { radialaxis: { visible: true } } })}
    config={{ displayModeBar: false }} label="Matchup team ratings" />
}

function LineMovement({ game, lines }) {
  const matches = lines.filter(line => teamKey(line.home_team) === teamKey(game.home_team) &&
    teamKey(line.away_team) === teamKey(game.away_team)).sort((a, b) => a.fetched_at.localeCompare(b.fetched_at))
  if (!matches.length) return null
  if (matches.length === 1) return <p className="muted">Line movement: one snapshot available.</p>
  const first = matches[0]
  const last = matches.at(-1)
  return <><h3>Line Movement</h3>
    <DataTable label="Line movement" rows={[
      ['Spread', 'consensus_spread'], ['Total', 'consensus_total'],
      [`${game.home_team} ML`, 'best_home_ml'], [`${game.away_team} ML`, 'best_away_ml'],
    ].filter(([, key]) => number(first[key]) !== null && number(last[key]) !== null)
      .map(([Market, key]) => ({ Market, Opening: first[key], Latest: last[key],
        Change: signed(last[key] - first[key], key.endsWith('_ml') ? 0 : 1) }))} />
    <small>{matches.length} snapshots · {first.fetched_at.replace('T', ' ')} to {last.fetched_at.replace('T', ' ')}</small>
  </>
}

function OddsTable({ game, odds, money, catalog, lines }) {
  const books = [...new Set([...catalog.sportsbooks, ...Object.keys(odds?.home_ml ?? {}), ...Object.keys(odds?.away_ml ?? {})])]
  const rows = books.filter(book => odds?.home_ml?.[book] != null || odds?.away_ml?.[book] != null).map(book => ({
    Book: catalog.bookLabels[book] ?? book, 'Home ML': odds.home_ml?.[book], 'Away ML': odds.away_ml?.[book],
    Spread: odds.home_spread?.[book], Total: odds.total?.[book],
    'Over Odds': odds.over_odds?.[book], 'Under Odds': odds.under_odds?.[book],
  }))
  const columns = ['Book', ...['Home ML', 'Away ML'].map(key => [key, key, v => signed(v, 0)]),
    ['Spread', 'Spread', signed], ['Total', 'Total', fixed], ...['Over Odds', 'Under Odds'].map(key => [key, key, v => signed(v, 0)])]
  return <Details title="Multi-Book Odds & Expected Value">
    <DataTable rows={rows} columns={columns} label="Sportsbook odds" empty="No live odds available for this game."
      highlight={(row, key) => money.some(bet => row.Book === bet.book && key === (bet.side === 'home' ? 'Home ML' : 'Away ML'))} />
    {money.length > 0 && <><h3>Expected Value vs Best Available Line</h3>
      <Metrics items={money.flatMap(bet => [
        [`${bet.team} EV at ${bet.book}`, `$${signed(bet.ev, 2)}`, 'per $100'],
        [`${bet.team} Quarter Kelly`, percent(bet.fraction, 1), 'of bankroll'],
      ])} /></>}
    <LineMovement game={game} lines={lines} />
  </Details>
}

function GameCard({ game, context, catalog, showOdds }) {
  const { odds, totals, teams, estimated, ratings, officials, lines } = context
  const gameOdds = findOdds(game, odds)
  const { total, spread, money } = market(game, gameOdds, totals, catalog.bookLabels)
  const best = [...money].sort((a, b) => b.ev - a.ev)[0]
  const refs = officials.filter(row => String(row.NBA_GAME_ID) === String(game.game_id)).sort((a, b) => a.ORDER - b.ORDER)
  const teamRatings = [game.home_team, game.away_team].flatMap(name => {
    const row = ratings.find(team => name.toLowerCase().includes(String(team.TEAM).toLowerCase())) ??
      ratings.find(team => teamKey(team.TEAM) === teamKey(name))
    return row ? [['SAR', 'SAR', 2], ['eDIFF', 'eDIFF', 2], ['eWIN%', 'eWIN%', 3]].map(([key, label, digits]) =>
      [`${name} ${label}`, fixed(row[key], digits)]) : []
  })
  return <Details title={`${matchup(game)} | Away ${percent(game.away_win_prob)} / Home ${percent(game.home_win_prob)}`} open>
    <div className={teams.length ? 'two-column' : ''}><div className="stack">
      <ProbabilityBar game={game} />
      <Metrics items={[[ 'Home Win %', percent(game.home_win_prob) ], ['Away Win %', percent(game.away_win_prob)],
        ['Model Spread', modelSpread(game)], ...(game.edge != null ? [['Edge vs Market', `${signed(game.edge * 100)}%`]] : [])]} />
      <p>Confidence: <Confidence level={game.confidence} /></p>
      {game.elo_prob != null && <small>Elo: {percent(game.elo_prob)} · ML: {percent(game.ml_prob)}</small>}
    </div>{teams.length > 0 && <Radar game={game} teams={teams} estimated={estimated} />}</div>
    {(spread || total?.predicted_total || best) && <><h3>Betting Signals</h3><Metrics items={[
      ['Spread Cover', spread ? (spread.edge ? `${spread.team} ${signed(spread.line)}` : 'Projected push') : 'No line available',
        spread && `Model ${signed(spread.model)} · Consensus ${signed(spread.line)}`],
      ['Over/Under', total?.direction, total?.predicted_total != null ?
        `Model ${fixed(total.predicted_total)} · Line ${fixed(total.consensus_line)} · ${percent(total.confidence)} confidence` : null],
      ['Best ML Value', best?.team, best ? `$${signed(best.ev, 2)} per $100 at ${best.book}` : null],
    ]} /></>}
    {teamRatings.length > 0 && <><h3>nbastuffer Advanced Ratings</h3><Metrics items={teamRatings} /></>}
    <Details title="Game Officials"><DataTable rows={refs} label="Game officials" empty="The referee crew has not been posted for this game."
      columns={[[ 'ORDER', 'Order' ], ['REFEREE', 'Referee'], ['SOURCE', 'Source'], ['CALLED_FOULS_PER_GAME', 'Fouls/G'],
        ['HOME_WIN_PCT', 'Home Win %'], ['FOUL_PCT_ROAD', 'Road Foul %'], ['FOUL_PCT_HOME', 'Home Foul %'],
        ['FOUL_DIFFERENTIAL', 'Foul Differential'], ['EXPERIENCE_YEARS', 'Experience (years)']]} /></Details>
    {showOdds && <OddsTable game={game} odds={gameOdds} money={money} catalog={catalog} lines={lines} />}
  </Details>
}

export default function Games({ catalog }) {
  const [date, setDate] = useState(() => latestSlate(catalog, nbaToday()))
  const [confidence, setConfidence] = useState('All')
  const [showOdds, setShowOdds] = useState(true)
  const [showInjuries, setShowInjuries] = useState(false)
  const games = useRows(catalog, date ? `games/${date}.json` : null)
  const slate = games.rows.filter(game => confidence === 'All' || game.confidence === confidence)
  const season = slate.length && catalog.currentSeason
  const current = date === catalog.date
  const { data: odds } = useSnapshot(catalog, showOdds && current && season ? 'odds.json' : null)
  const { data: totals } = useSnapshot(catalog, season ? 'totals.json' : null)
  const { rows: teams } = useRows(catalog, season ? `team-stats/${season}.json` : null)
  const { rows: estimated } = useRows(catalog, season ? `team-metrics/${season}.json` : null)
  const { rows: ratings } = useRows(catalog, season ? `nbastuffer-teams/${season}/regular.json` : null)
  const { rows: officials } = useRows(catalog, season && current ? 'referees.json' : null)
  const { rows: lines } = useRows(catalog, showOdds && season ? `lines/${date}.json` : null)
  const injuries = useRows(catalog, showInjuries && catalog.date === nbaToday() ? 'injuries.json' : null)
  const context = { odds: odds ?? [], totals, teams, estimated, ratings, officials, lines }
  return <>
    <PageTitle title="Game Predictions">Model win probabilities, matchup analysis, and market lines.</PageTitle>
    <Filters>
      <Field label="Game Date" type="date" value={date} onChange={setDate} />
      <Select label="Confidence Filter" options={['All', 'High', 'Medium', 'Low']} value={confidence} onChange={setConfidence} />
      <Check label="Show injury report" value={showInjuries} onChange={setShowInjuries} />
      <Check label="Show multi-book odds" value={showOdds} onChange={setShowOdds} />
    </Filters>
    {date && <p className="muted">Predictions for {describeDate(date)}</p>}
    <DataState result={games} empty={!slate.length && (games.rows.length ? `No ${confidence.toLowerCase()} confidence games for this date.` : 'No games found for this date.')}>
      <Metrics items={summary(slate).map(([label, value]) => [label, label === 'Avg Conviction' ? percent(value) : value])} />
      {showOdds && <Bankroll games={slate} odds={context.odds} labels={catalog.bookLabels} />}
      {slate.map(game => <GameCard key={game.game_id} game={game} context={context} catalog={catalog} showOdds={showOdds} />)}
    </DataState>
    {showInjuries && <><hr /><h2>Current Injury Report</h2><DataState result={injuries}>
      <DataTable rows={[...injuries.rows].sort((a, b) => String(a.team).localeCompare(String(b.team)) ||
        String(a.status).localeCompare(String(b.status)))} label="Injuries" empty="No injury data available."
      columns={[[ 'team', 'Team' ], ['player_name', 'Player'], ['position', 'Position'], ['status', 'Status'], ['description', 'Description']]} />
    </DataState></>}
  </>
}
