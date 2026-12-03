import { existsSync } from 'node:fs'
import { resolve } from 'node:path'
import { expect, it } from 'vitest'
import { MOVES } from './moves'

// A move without a card picture shows as a blank tile in the library. Fix with: npm run demo:stills
it('every 3D move has its card picture', () => {
  expect(Object.keys(MOVES).filter((id) => !existsSync(resolve(process.cwd(), `public/demo-still/${id}.jpg`)))).toEqual([])
})
