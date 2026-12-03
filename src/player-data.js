import { dayOf, number } from './snapshots.js'

export const summaryStats = ['PTS', 'REB', 'AST', 'FG3M', 'STL', 'MIN']
export const propStats = ['PTS', 'REB', 'AST', '3PM', 'PRA', 'STL', 'BLK', 'STL+BLK']
export const propColumn = stat => ({ '3PM': 'FG3M', 'STL+BLK': 'STL_BLK' })[stat] ?? stat

export function sortedPlayers(players, query = '') {
  const search = query.trim().toLowerCase()
  return players.filter(player => player.full_name.toLowerCase().includes(search))
    .sort((a, b) => a.full_name.localeCompare(b.full_name))
}

export function decorateLog(rows) {
  const sorted = rows.map(game => ({ ...game, GAME_DATE: dayOf(game.GAME_DATE) })).filter(game => game.GAME_DATE)
    .sort((a, b) => a.GAME_DATE.localeCompare(b.GAME_DATE))
  return sorted.map((row, index) => {
    const previous = sorted[index - 1]
    const combine = (...stats) => stats.every(stat => number(row[stat]) !== null) ?
      stats.reduce((sum, stat) => sum + Number(row[stat]), 0) : null
    return {
      ...row,
      MIN: typeof row.MIN === 'string' ? Number(row.MIN.match(/^\d+/)?.[0] ?? 0) : row.MIN,
      IS_HOME: String(row.MATCHUP).includes('vs.'),
      IS_B2B: previous ? new Date(row.GAME_DATE) - new Date(previous.GAME_DATE) <= 86400000 : false,
      PRA: combine('PTS', 'REB', 'AST'), STL_BLK: combine('STL', 'BLK'),
      PA: combine('PTS', 'AST'), PR: combine('PTS', 'REB'),
    }
  })
}

export function normalOver(line, model) {
  // Standard normal CDF via Abramowitz and Stegun 26.2.17.
  const z = (line - model.mean) / model.std
  const t = 1 / (1 + 0.2316419 * Math.abs(z))
  const upper = Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI) * t *
    (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))))
  return Number(Math.min(.99, Math.max(.01, z < 0 ? 1 - upper : upper)).toFixed(3))
}

export const logColumns = [
  ['GAME_DATE', 'Date'], ['MATCHUP', 'Matchup'], ['WL', 'W/L'], ['MIN', 'Min'], ['PTS', 'Pts'], ['REB', 'Reb'],
  ['AST', 'Ast'], ['FG3M', '3PM'], ['FG_PCT', 'FG%'], ['FT_PCT', 'FT%'], ['STL', 'Stl'], ['BLK', 'Blk'],
  ['TOV', 'Tov'], ['PLUS_MINUS', '+/-'],
]

export const rateOver = (rows, stat, line) => rows.length ? rows.filter(row => row[stat] != null && row[stat] > line).length / rows.length : null
