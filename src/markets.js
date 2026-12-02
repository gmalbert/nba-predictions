import { mean, number, signed } from './snapshots.js'

export const teamKey = name => String(name ?? '').trim().toLowerCase().split(/\s+/).at(-1)
export const matchup = game => `${game.away_team} @ ${game.home_team}`

export function modelSpread(game) {
  const margin = number(game.predicted_spread)
  if (margin === null) return '—'
  return margin === 0 ? "Pick'em" : `${margin > 0 ? game.home_team : game.away_team} ${signed(-Math.abs(margin))}`
}

export function spreadSignal(game, line) {
  const margin = number(game.predicted_spread)
  if (margin === null || line === null) return null
  const edge = Number((margin + line).toFixed(10))
  if (edge < 0) return { team: game.away_team, model: margin, line: -line, edge: -edge }
  return { team: game.home_team, model: -margin, line, edge }
}

export function moneylines(game, odds, labels) {
  return ['home', 'away'].flatMap(side => {
    const probability = number(game[`${side}_win_prob`])
    const [book, price] = Object.entries(odds?.[`${side}_ml`] ?? {})
      .filter(([, value]) => number(value) && Math.abs(value) >= 100).sort((a, b) => b[1] - a[1])[0] ?? []
    if (!book || probability === null) return []
    const payout = price > 0 ? price : 10000 / -price
    const ev = Number((probability * payout - (1 - probability) * 100).toFixed(2))
    const decimal = 1 + payout / 100
    const fullKelly = Number(Math.max((decimal * probability - (1 - probability)) / decimal, 0).toFixed(4))
    return [{ side, team: game[`${side}_team`], book: labels[book] ?? book, price, probability, ev, fraction: fullKelly / 4 }]
  })
}

export function findOdds(game, odds) {
  return odds.find(line => teamKey(line.home_team) === teamKey(game.home_team) &&
    teamKey(line.away_team) === teamKey(game.away_team))
}

export function market(game, odds, totals, labels) {
  const line = mean(Object.values(odds?.total ?? {}))
  const pair = `${game.home_team_id}:${game.away_team_id}`
  return {
    total: totals?.[line === null ? pair : `${pair}:${line.toFixed(8)}`],
    spread: spreadSignal(game, mean(Object.values(odds?.home_spread ?? {}))),
    money: moneylines(game, odds, labels),
  }
}

export function summary(games) {
  return [
    ['Total Games', games.length],
    ['High Confidence', games.filter(game => game.confidence === 'High').length],
    ['Medium Confidence', games.filter(game => game.confidence === 'Medium').length],
    ['Avg Conviction', mean(games.map(game => {
      const probability = Math.min(game.home_win_prob, .99)
      return Math.max(probability, 1 - probability)
    }))],
  ]
}
