import { defineConfig } from 'vite'
import { existsSync } from 'node:fs'

export default defineConfig(({ command }) => {
  if (command === 'build') {
    for (const [file, script] of [['data/catalog.json', 'data:build'], ['runtime/packages.json', 'runtime:build'],
      ['native-client/frontend.json', 'runtime:build']]) {
      if (!existsSync(new URL(`./public/${file}`, import.meta.url))) {
        throw new Error(`Missing ${file}. Run npm run ${script} first.`)
      }
    }
  }
  return {}
})
