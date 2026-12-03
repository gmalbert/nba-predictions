import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { extname, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const origin = 'https://nba-preview.test/'
const dist = fileURLToPath(new URL('../dist', import.meta.url))
const read = path => JSON.parse(readFileSync(resolve(dist, path), 'utf8'))
const mime = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css',
  '.json': 'application/json', '.webp': 'image/webp', '.svg': 'image/svg+xml' }
const catalog = read('data/catalog.json')
const files = new Set(catalog.files)
const season = [...catalog.seasons].reverse().find(value => [
  `standings/${value}.json`, `team-stats/${value}.json`, `team-logs/${value}.json`,
  `player-stats/${value}.json`, `players/${value}/2544.json`,
].every(name => files.has(name)))
const date = catalog.files.filter(name => name.startsWith('games/')).at(-1)?.slice(6, -5)
assert(season && date, 'Build the site snapshots with a season of historical data before running the smoke test.')
for (const legacy of ['runtime', 'native-client', 'native-worker.js', 'data/pages.zip']) {
  assert(!existsSync(resolve(dist, legacy)), `Unexpected browser runtime asset: ${legacy}`)
}

async function preview(context) {
  // Use the contents of dist over a simulated Pages origin, including its SPA deep-link fallback.
  await context.route(origin + '**', route => {
    const request = route.request()
    const path = new URL(request.url()).pathname.slice(1)
    const file = resolve(dist, !extname(path) && request.isNavigationRequest() ? 'index.html' : path)
    return file.startsWith(dist + sep) && existsSync(file)
      ? route.fulfill({ path: file, contentType: mime[extname(file)] })
      : route.fulfill({ status: 404 })
  })
}

async function verifyDesktop(browser) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } })
  await preview(context)
  const page = await context.newPage()
  page.setDefaultTimeout(12000)
  const paths = [], errors = [], sockets = []
  page.on('request', request => paths.push(new URL(request.url()).pathname))
  page.on('pageerror', error => errors.push(error.message))
  page.on('websocket', socket => sockets.push(socket.url()))
  const heading = name => page.getByRole('heading', { name, exact: true })
  const table = name => page.getByRole('table', { name, exact: true })
  const field = name => page.getByLabel(name, { exact: true })
  const tab = name => page.getByRole('tab', { name, exact: true }).click()

  await page.clock.setFixedTime(new Date(`${catalog.date}T17:00:00Z`))
  await page.goto(origin)
  await heading('Explore').waitFor()
  const today = `games/${catalog.date}.json`
  if (files.has(today)) {
    const count = read(`data/${today}`).data.length
    await page.getByRole('heading', { name: new RegExp(`Today['’]s Matchups \\(${count}\\)`) }).waitFor()
  }
  assert(!paths.some(path => path.includes('/plot-')), 'Home fetched the chart library.')
  await page.getByRole('radio', { name: 'Dark', exact: true }).check()
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark')
  await page.evaluate(() => { window.print = () => { window.printInvoked = true } })
  await page.getByLabel('Main menu', { exact: true }).click()
  await page.getByRole('button', { name: 'Print', exact: true }).click()
  assert(await page.evaluate(() => window.printInvoked))

  await page.getByRole('navigation').getByRole('link', { name: 'Standings' }).click()
  if (files.has(`standings/${catalog.currentSeason}.json`)) await table('Eastern Conference').waitFor()
  await field('Season').selectOption(season)
  await table('Eastern Conference').waitFor()
  await tab('Western Conference')
  await table('Western Conference').waitFor()
  const tools = page.getByRole('tabpanel', { name: 'Western Conference' })
  await tools.getByText('Table tools', { exact: true }).click()
  await tools.getByLabel('Find in table', { exact: true }).fill('Lakers')
  assert.equal(await table('Western Conference').locator('tbody tr').count(), 1)
  const download = page.waitForEvent('download')
  await tools.getByRole('button', { name: 'Download CSV' }).click()
  assert.equal((await download).suggestedFilename(), 'western-conference.csv')
  await page.getByRole('radio', { name: 'Division', exact: true }).check()
  await heading('Atlantic').waitFor()
  await page.goBack()
  await heading('Explore').waitFor()

  await page.goto(origin + 'Game_Predictions')
  await field('Game Date').fill(date)
  await page.getByText('Total Games', { exact: true }).waitFor()
  await page.getByText('Game Officials', { exact: true }).first().click()
  await field('Show multi-book odds').uncheck()
  assert.equal(await page.getByText('Multi-Book Odds & Expected Value', { exact: true }).count(), 0)
  await field('Show injury report').check()
  await heading('Current Injury Report').waitFor()

  await page.goto(origin + 'Team_Stats')
  if (files.has(`team-stats/${catalog.currentSeason}.json`)) await table('Offense rankings').waitFor()
  await field('Season').selectOption(season)
  await table('Offense rankings').waitFor()
  await page.getByRole('radio', { name: 'Team Trends' }).check()
  await field('Rolling Window (games)').selectOption('5')
  await heading(`Rolling 5-Game Trends · ${season}`).waitFor()
  await page.locator('.js-plotly-plot').first().waitFor()
  await page.getByRole('radio', { name: 'Advanced Metrics', exact: true }).check()
  await heading(`Advanced Metrics Comparison · ${season}`).waitFor()
  await page.getByRole('radio', { name: 'External Advanced' }).check()
  await tab('databallr Efficiency')
  await page.getByText(/Offensive and defensive ratings and efficiency/).waitFor()

  await page.goto(origin + 'Player_Stats')
  await field('Season').selectOption(season)
  await field('Search Player').fill('LeBron James')
  await table('Game log').waitFor()
  await tab('Splits')
  await table('Player splits').waitFor()
  await tab('Prop Research')
  await table('Prop research').waitFor()
  await field('Compare Players').check()
  await field('Compare With').selectOption({ label: 'Stephen Curry' })
  await table('Player comparison').waitFor()

  await page.goto(origin + 'Model_Performance')
  await field('Evaluation Season').selectOption(season)
  await field('Model').selectOption('Logistic Regression')
  await heading('Feature Importance').waitFor()
  await page.getByRole('heading', { name: /Cumulative P&L/ }).waitFor()
  await page.locator('.chart-card').first().scrollIntoViewIfNeeded()
  await page.locator('.js-plotly-plot').first().waitFor()

  // Check the offline preview before substituting controlled calculator inputs.
  if (!catalog.files.some(file => file.startsWith(`players/${catalog.currentSeason}/`))) {
    await page.goto(origin + 'Pick_6')
    await page.getByText(/Historical analysis using/).waitFor()
    await table('Top prop picks').waitFor()
  }
  // Use cached historical data with known model inputs to check both outcomes.
  await page.route('**/data/catalog.json', route => route.fulfill({ json: { ...catalog, currentSeason: season } }))
  await page.route('**/data/prop-distributions.json', route =>
    route.fulfill({ json: { 2544: { PTS: { mean: 25, std: 5 } } } }))
  await page.goto(origin + 'Pick_6')
  await table('Top prop picks').waitFor()
  await tab('Top Scorers')
  await table('Points leaders').waitFor()
  await tab('DK Pick 6 Calculator')
  await field('Search for a player').fill('LeBron James')
  await field('DraftKings Pick 6 Line for PTS').fill('19.5')
  await heading('MORE · ELITE').waitFor()
  await field('DraftKings Pick 6 Line for PTS').fill('39.5')
  await heading('LESS · ELITE').waitFor()
  await tab('Player Search')
  await field('Search for a player (type to filter)').fill('LeBron James')
  await table('Player season game log').waitFor()
  assert.deepEqual(errors, [])
  assert.deepEqual(sockets, [])
  assert(!paths.some(path => /^\/(runtime|native-client|_stcore)\//.test(path)))
  await context.close()
}

async function verifyMobile(browser) {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true })
  await preview(context)
  const page = await context.newPage()
  await page.goto(origin)
  const menu = page.getByRole('button', { name: 'Menu' })
  assert.equal(await menu.getAttribute('aria-expanded'), 'false')
  await menu.click()
  await page.getByRole('navigation').getByRole('link', { name: 'Game Predictions' }).click()
  await page.getByRole('heading', { name: 'Game Predictions', exact: true }).waitFor()
  assert.equal(await menu.getAttribute('aria-expanded'), 'false')
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth))
  await context.close()
}

const browser = await chromium.launch({ executablePath: process.env.NBA_CHROMIUM_PATH })
try {
  await verifyDesktop(browser)
  await verifyMobile(browser)
  console.log('Passed all seven React routes, desktop and mobile controls, and browser runtime checks.')
} finally {
  await browser.close()
}
