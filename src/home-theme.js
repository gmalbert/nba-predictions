import './home-theme.css'

const preferences = ['light', 'dark', 'system']
const storageKey = 'betting-baseline-home-theme'
const systemTheme = window.matchMedia('(prefers-color-scheme: dark)')
const app = document.getElementById('root')
const documentElement = document.documentElement
let preference = 'system'

try {
  const saved = window.localStorage.getItem(storageKey)
  if (preferences.includes(saved)) preference = saved
} catch {
  // The theme still works for the current session if storage is disabled.
}

function applyTheme() {
  const theme = preference === 'system' ? (systemTheme.matches ? 'dark' : 'light') : preference
  if (documentElement.dataset.bbTheme === theme) return

  documentElement.dataset.bbTheme = theme
  document.dispatchEvent(new Event('betting-baseline-theme'))
}

function updateAppControls() {
  app.querySelector('[data-testid="stExpandSidebarButton"]')?.setAttribute('aria-label', 'Menu')
  app.querySelector('[data-testid="stSidebarCollapseButton"] button')?.setAttribute('aria-label', 'Close menu')

  const host = document.getElementById('bb-theme-picker')
  if (!host || host.firstElementChild) return

  const picker = document.createElement('fieldset')
  const legend = document.createElement('legend')
  legend.textContent = 'Theme'
  picker.append(legend)

  for (const value of preferences) {
    const label = document.createElement('label')
    const input = document.createElement('input')
    input.type = 'radio'
    input.name = storageKey
    input.value = value
    input.checked = preference === value

    const option = document.createElement('span')
    option.textContent = value[0].toUpperCase() + value.slice(1)
    label.append(input, option)
    picker.append(label)
  }

  picker.addEventListener('change', ({ target }) => {
    preference = target.value
    try {
      window.localStorage.setItem(storageKey, preference)
    } catch {
      // Keep the selected mode in memory if browser storage is unavailable.
    }
    applyTheme()
  })
  host.append(picker)
}

systemTheme.addEventListener('change', applyTheme)
new MutationObserver(updateAppControls).observe(app, { childList: true, subtree: true })
applyTheme()
updateAppControls()
