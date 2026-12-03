import { percent } from './snapshots'

export function Confidence({ level }) {
  return <span className={`badge ${level?.toLowerCase() ?? ''}`}>{level ?? 'Unknown'}</span>
}

export function ProbabilityBar({ game }) {
  return <div className="probabilities" aria-label={`Win probability: ${game.home_team} ${percent(game.home_win_prob)}, ${game.away_team} ${percent(game.away_win_prob)}`}>
    <div className="prob-bar" aria-hidden="true">
      <span style={{ width: percent(game.home_win_prob, 2), background: '#1d428a' }}>{percent(game.home_win_prob)}</span>
      <span style={{ width: percent(game.away_win_prob, 2), background: '#c8102e' }}>{percent(game.away_win_prob)}</span>
    </div>
    <div className="prob-legend"><span>{game.home_team}</span><span>{game.away_team}</span></div>
  </div>
}
