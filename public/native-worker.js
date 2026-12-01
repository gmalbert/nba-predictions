/* global loadPyodide */

let receiver

async function fetchAsset(path, type) {
  const response = await fetch(path)
  if (!response.ok) throw new Error(`Unable to load ${path} (${response.status})`)
  return response[type]()
}

function readSnapshot(name) {
  const request = new XMLHttpRequest()
  request.open('GET', `/data/${name}`, false)
  request.send()
  if (request.status !== 200) throw new Error(`Missing data snapshot ${name} (${request.status})`)
  return request.responseText
}

async function initialize() {
  const runtimeRoot = new URL('/runtime/', self.location.href).href
  importScripts(`${runtimeRoot}pyodide.js`)
  const [pyodide, source, catalog, config] = await Promise.all([
    loadPyodide({ indexURL: runtimeRoot }),
    fetchAsset('/data/pages.zip', 'arrayBuffer'),
    fetchAsset('/data/catalog.json', 'text'),
    fetchAsset('/runtime/packages.json', 'json'),
  ])
  await pyodide.loadPackage(config.packages)
  await pyodide.loadPackage(config.wheels.map(name => `${runtimeRoot}${name}`), { checkIntegrity: false })
  pyodide.FS.mkdir('/app')
  pyodide.unpackArchive(source, 'zip', { extractDir: '/app' })
  pyodide.globals.set('catalog_json', catalog)
  pyodide.globals.set('read_snapshot', readSnapshot)
  pyodide.globals.set('emit_message', data => self.postMessage({ data }))
  await pyodide.runPythonAsync(`
import os, sys
os.chdir('/app')
sys.path.insert(0, '/app')
import native
await native.configure('/app', read_snapshot, catalog_json, emit_message)
`)
  return pyodide.globals.get('native').receive
}

let requests = Promise.resolve()
self.addEventListener('message', ({ data }) => {
  requests = requests.then(async () => {
    receiver ??= initialize()
    const receive = await receiver
    receive(new Uint8Array(data))
  }).catch(error => self.postMessage({ error: error.message }))
})
