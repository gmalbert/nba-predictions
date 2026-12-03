import { defineConfig } from 'vite'
import { copyFileSync, mkdirSync, readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const publicDirectory = fileURLToPath(new URL('./public/', import.meta.url))

function publishSnapshots() {
  let files
  return {
    name: 'nba-snapshots',
    apply: 'build',
    buildStart() {
      let catalog
      try {
        catalog = JSON.parse(readFileSync(resolve(publicDirectory, 'data/catalog.json'), 'utf8'))
      } catch (error) {
        if (error.code === 'ENOENT') throw new Error('Missing data/catalog.json. Run npm run data:build first.')
        throw error
      }
      const snapshots = catalog.files.filter(name => name !== 'catalog.json')
      files = ['_headers', 'basketball.svg', 'data/catalog.json', ...snapshots.map(name => {
        if (!/^(?:[\w-]+\/)*[\w-]+\.json$/.test(name)) throw new Error(`Invalid NBA snapshot path: ${name}`)
        return `data/${name}`
      })]
    },
    writeBundle(options) {
      for (const file of files) {
        const destination = resolve(options.dir, file)
        mkdirSync(dirname(destination), { recursive: true })
        copyFileSync(resolve(publicDirectory, file), destination)
      }
    },
  }
}

export default defineConfig(({ command }) => ({
  esbuild: { jsx: 'automatic' },
  publicDir: command === 'build' ? false : publicDirectory,
  plugins: [publishSnapshots()],
}))
