import { expect, test } from 'vitest'
import { sessionShare } from './shareStats'
import type { HistoryEntry } from './storage'

const set = (kg: number, reps: number) => ({ kg, reps })
const prev: HistoryEntry = { id: 'g', title: 'Gym', type: 'gym', date: '2026-11-10', minutes: 50, rpe: 7, lifts: [{ ex: 'bench-press', name: 'Bench press', sets: [set(70, 5)] }] }
const gym: HistoryEntry = { id: 'g', title: 'Gym', type: 'gym', date: '2026-11-20', minutes: 52, rpe: 8, effort: 8, lifts: [{ ex: 'bench-press', name: 'Bench press', sets: [set(60, 8), set(80, 5)] }] }

test('gym card: time and calories only, the streak flame is the picture (no best set, no set bars)', () => {
  const s = sessionShare(gym, [prev, gym], 72)
  expect(s.stats.map((x) => x.value)).toEqual(['52 min', expect.stringMatching(/^~\d+–\d+$/)]) // calories: a range
  expect(s.graphic).toEqual({ type: 'flame' })
})
test('football card: time, corner shots and clean dribbles; on target is drawn in the shot map', () => {
  const fb: HistoryEntry = { id: 'f', title: 'Finishing', type: 'football', date: '2026-11-21', minutes: 45, drills: 6, tally: { shots: 24, onTarget: 17, corners: 6, dribbles: 12 } }
  const s = sessionShare(fb, [fb], 72)
  expect(s.stats.map((x) => [x.label, x.value])).toEqual([['Time', '45 min'], ['Corner shots', '6'], ['Clean dribbles', '12']])
  // no dribbles counted: on target takes the third spot
  expect(sessionShare({ ...fb, tally: { shots: 24, onTarget: 17, corners: 0 } }, [fb], 72).stats.map((x) => x.value)).toEqual(['45 min', '0', '17/24'])
  expect(s.graphic).toEqual({ type: 'shots', shots: 24, onTarget: 17, corners: 6 })
})
test('football card: dribbles, wall passes and juggles from the tally (two at most), no shot map', () => {
  const fb: HistoryEntry = { id: 'f', title: 'Ball work', type: 'football', date: '2026-11-21', minutes: 30, drills: 4, tally: { dribbles: 40, passes: 22, juggles: 55 } }
  const s = sessionShare(fb, [fb], 72)
  expect(s.stats.map((x) => x.value)).toEqual(['30 min', '40', '22'])
  expect(s.graphic).toEqual({ type: 'flame' })
})
