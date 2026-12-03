import { DataState, Metrics, Notice, PageTitle } from '../components'
import { Confidence, ProbabilityBar } from '../game-ui'
import { findOdds, market, matchup, modelSpread, summary } from '../markets'
import { describeDate, fixed, latestSlate, nbaToday, percent, signed, useRows, useSnapshot } from '../snapshots'

const destinations = [
  ['Game_Predictions', 'Game Predictions', 'Win probabilities, spreads, and matchup analysis'],
  ['Pick_6', 'Pick 6', 'Compare player props with model projections'],
  ['Standings', 'Standings', 'Conference and division standings'],
  ['Team_Stats', 'Team Stats', 'Team ratings, trends, and comparisons'],
  ['Player_Stats', 'Player Stats', 'Player game logs and rolling averages'],
  ['Model_Performance', 'Model Performance', 'Model accuracy, calibration, and feature importance'],
]
const destinationIcons = ['🏀', '🎯', '🏆', '📊', '👤', '🔬']

function bestBets(games, odds, totals, labels) {
  const bets = games.flatMap(game => {
    const { spread, total, money } = market(game, findOdds(game, odds), totals, labels)
    return [
      ...money.map(pick => ({ game, type: 'Moneyline', className: 'money', score: pick.ev, pick: `${pick.team} ML`,
        detail: `EV: $${signed(pick.ev, 2)} per $100 · ${signed(pick.price, 0)} at ${pick.book}` })),
      ...(spread?.edge > 0 ? [{ game, type: 'Spread', className: 'spread', score: spread.edge,
        pick: `${spread.team} ${signed(spread.line)}`,
        detail: `Model: ${signed(spread.model)} · Consensus: ${signed(spread.line)} · Edge: ${fixed(spread.edge)}` }] : []),
      ...(total?.confidence && ['OVER', 'UNDER'].includes(total.direction) ? [{ game, type: 'Over/Under', className: 'totals',
        score: total.confidence, pick: `${total.direction} ${fixed(total.consensus_line)}`,
        detail: `Model: ${fixed(total.predicted_total)} pts · ${percent(total.confidence)} confidence` }] : []),
    ]
  }).sort((a, b) => b.score - a.score)
  if (bets.length) return ['Moneyline', 'Spread', 'Over/Under'].map(type => bets.find(bet => bet.type === type)).filter(Boolean)
  return games.filter(game => game.confidence === 'High').map(game => ({
    game, type: 'Moneyline', className: 'money', pick: `${game.home_win_prob >= .5 ? game.home_team : game.away_team} ML`,
    detail: `Win probability: ${percent(Math.max(game.home_win_prob, game.away_win_prob))}`,
  }))
}

export default function Home({ catalog }) {
  const today = nbaToday()
  const date = latestSlate(catalog, today)
  const current = date === today
  const games = useRows(catalog, `games/${date}.json`)
  const { data: odds } = useSnapshot(catalog, date === catalog.date ? 'odds.json' : null)
  const { data: totals } = useSnapshot(catalog, games.rows.length ? 'totals.json' : null)
  const { data: evaluation } = useSnapshot(catalog, 'eval-metrics.json')
  const metrics = summary(games.rows).map(([label, value]) => [
    label === 'Total Games' && current ? "Today's Games" : label,
    label === 'Avg Conviction' ? percent(value) : games.loading ? '—' : value,
  ])
  const best = bestBets(games.rows, odds ?? [], totals, catalog.bookLabels)
  return <>
    <PageTitle title="Betting Baseline">NBA Predictions · {catalog.currentSeason} · {describeDate(date)}</PageTitle>
    {!current && <Notice>Showing the latest saved slate, from {describeDate(date)}.</Notice>}
    <div className="home-metrics">
      <Metrics items={[...metrics, ['Model Accuracy', percent(evaluation?.accuracy, 1), null, 'Ensemble accuracy on held-out games.']]} />
    </div>
    <DataState result={games} empty={!games.rows.length && 'This snapshot has no predictions for today.'}>
      <div className="two-column">
        <section className="stack"><h2>{current ? "Today's Matchups" : 'Saved Matchups'} ({games.rows.length})</h2>
          {games.rows.map(game => <article className="card home-matchup" key={game.game_id}>
            <div>
              <div><strong>{matchup(game)}</strong> · {modelSpread(game)}</div>
              <ProbabilityBar game={game} />
            </div>
            <div className="home-pick"><Confidence level={game.confidence} />
              <small>Pick: {game.home_win_prob >= .5 ? game.home_team : game.away_team}</small>
            </div>
          </article>)}
        </section>
        <section className="stack"><h2>{current ? 'Best Bets Today' : 'Saved Betting Signals'}</h2>
          {best.length ? best.map(bet => <article key={`${bet.game.game_id}-${bet.type}`} className={`card bet ${bet.className}`}>
            <small>{bet.type} · {matchup(bet.game)}</small><h3>{bet.pick}</h3><small>{bet.detail}</small>
          </article>) : <Notice>This snapshot has no picks for this slate.</Notice>}
        </section>
      </div>
    </DataState>
    <hr /><h2>Explore</h2>
    <div className="cards explore-cards">{destinations.map(([path, title, description], index) =>
      <a className="shortcut" href={`/${path}`} key={path}>
        <span className="explore-icon" aria-hidden="true">{destinationIcons[index]}</span><strong>{title}</strong><span>{description}</span>
      </a>)}</div>
  </>
}
