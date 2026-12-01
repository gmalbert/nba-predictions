import './home-theme.js'

const worker = new Worker('/native-worker.js')
const NativeWebSocket = window.WebSocket
const originalFetch = window.fetch.bind(window)

const hostConfig = {
  allowedOrigins: [window.location.origin],
  useExternalAuthToken: false,
  enableCustomParentMessages: false,
  enforceDownloadInNewTab: false,
  metricsUrl: '',
  blockErrorDialogs: false,
  resourceCrossOriginMode: null,
}

window.fetch = (input, options) => {
  const url = new URL(input instanceof Request ? input.url : input, window.location.href)
  if (url.origin === window.location.origin) {
    if (url.pathname === '/_stcore/host-config') return Promise.resolve(Response.json(hostConfig))
    if (url.pathname === '/_stcore/health') return Promise.resolve(new Response('ok'))
    // Preserve route discovery when the client probes a deep link as a base URL.
    if (url.pathname.endsWith('/_stcore/health') || url.pathname.endsWith('/_stcore/host-config')) {
      return Promise.resolve(new Response(null, { status: 404 }))
    }
  }
  return originalFetch(input, options)
}

class BrowserSocket extends EventTarget {
  static CONNECTING = NativeWebSocket.CONNECTING
  static OPEN = NativeWebSocket.OPEN
  static CLOSING = NativeWebSocket.CLOSING
  static CLOSED = NativeWebSocket.CLOSED

  readyState = BrowserSocket.CONNECTING
  binaryType = 'blob'
  bufferedAmount = 0

  constructor(url, protocols) {
    super()
    const endpoint = new URL(url)
    if (endpoint.host !== window.location.host || endpoint.pathname !== '/_stcore/stream') {
      return new NativeWebSocket(url, protocols)
    }
    this.url = url
    worker.addEventListener('message', this.onWorkerMessage)
    queueMicrotask(() => {
      if (this.readyState !== BrowserSocket.CONNECTING) return
      this.readyState = BrowserSocket.OPEN
      this.dispatch('open', new Event('open'))
    })
  }

  onWorkerMessage = ({ data: { data, error } }) => {
    if (error) {
      console.error(error)
      this.dispatch('error', new Event('error'))
      return
    }
    const bytes = Uint8Array.from(atob(data), character => character.charCodeAt(0))
    const message = this.binaryType === 'arraybuffer' ? bytes.buffer : new Blob([bytes])
    this.dispatch('message', new MessageEvent('message', { data: message }))
  }

  dispatch(type, event) {
    this[`on${type}`]?.(event)
    this.dispatchEvent(event)
  }

  send(data) {
    if (this.readyState !== BrowserSocket.OPEN) throw new DOMException('WebSocket is not open', 'InvalidStateError')
    const bytes = data instanceof ArrayBuffer ? data.slice(0) : data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength)
    worker.postMessage(bytes, [bytes])
  }

  close() {
    if (this.readyState === BrowserSocket.CLOSING || this.readyState === BrowserSocket.CLOSED) return
    worker.removeEventListener('message', this.onWorkerMessage)
    this.readyState = BrowserSocket.CLOSING
    queueMicrotask(() => {
      this.readyState = BrowserSocket.CLOSED
      this.dispatch('close', new CloseEvent('close', { code: 1000, wasClean: true }))
    })
  }
}

window.WebSocket = BrowserSocket
window.prerenderReady = false

const response = await fetch('/native-client/frontend.json')
if (!response.ok) throw new Error(`Streamlit frontend unavailable (${response.status})`)
const { styles, preload, entry } = await response.json()
for (const href of styles) {
  const link = document.createElement('link')
  link.rel = 'stylesheet'
  link.href = href
  document.head.append(link)
}
for (const href of preload) {
  const link = document.createElement('link')
  link.rel = 'modulepreload'
  link.href = href
  document.head.append(link)
}
const script = document.createElement('script')
script.type = 'module'
script.src = entry
document.head.append(script)
