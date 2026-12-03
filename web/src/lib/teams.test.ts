import { describe, expect, it } from 'vitest'
import { CODE, cleanCode, postBodyOf, teamCardOf } from './teams'
import type { HistoryEntry } from './storage'

describe('team codes', () => {
  it('cleans what people type and matches the server rule (no 0/O, 1/I)', () => {
    expect(cleanCode(' abc-234 ')).toBe('ABC234')
    expect(CODE.test('ABC234')).toBe(true)
    expect(CODE.test('ABO234')).toBe(false)
    expect(CODE.test('ABC21')).toBe(false)
  })
})

describe('postBodyOf', () => {
  it('gym: effort, load and every set', () => {
    const h: HistoryEntry = { id: 'gym-upper', title: 'Upper', date: '2026-12-03', minutes: 52, type: 'gym', effort: 7.4, load: 385,
      lifts: [{ ex: 'bench', name: 'Bench press', sets: [{ kg: 60, reps: 8 }, { kg: 65, reps: 6 }, { kg: null, reps: null }] }, { name: 'Push-up', sets: [{ kg: null, reps: 20 }] }] }
    const b = postBodyOf(h)
    expect(b.stats).toEqual([{ k: 'effort', v: '7.4' }, { k: 'load', v: '385' }])
    expect(b.log).toEqual([{ n: 'Bench press', d: '60×8 · 65×6' }, { n: 'Push-up', d: '20' }])
  })
  it('football: the counts from Full time, no empty ones', () => {
    const h: HistoryEntry = { id: 'fb', title: 'Finishing', date: '2026-12-03', minutes: 40, rpe: 6, tally: { shots: 30, onTarget: 21, corners: 7, dribbles: 0 } }
    expect(postBodyOf(h).stats).toEqual([{ k: 'effort', v: '6' }, { k: 'target', v: '21/30' }, { k: 'corners', v: '7' }])
    expect(postBodyOf(h).log).toEqual([])
  })
})

describe('teamCardOf', () => {
  const history: HistoryEntry[] = [
    { id: 'a', title: 'Old', date: '2026-11-01', minutes: 30, type: 'gym' },
    { id: 'b', title: 'Gone', date: '2026-11-02', minutes: 30, deleted: true },
    { id: 'c', title: 'New', date: '2026-12-02', minutes: 44.6, effort: 6.25 },
  ]
  it('tests, newest-first log without deleted sessions, latest body', () => {
    const c = teamCardOf({ ratings: { date: '2026-11-20', raw: { PAC: 3.1, PHY: 230 }, stats: {} }, body: [{ date: '1', kg: 70, fat: 14 }, { date: '2', kg: 72 }], heightCm: 180 }, history)
    expect(c.tests).toEqual([{ s: 'PAC', v: 3.1 }, { s: 'PHY', v: 230 }])
    expect(c.log.map((x) => x.t)).toEqual(['New', 'Old'])
    expect(c.log[0]).toMatchObject({ k: 'football', m: 45, e: 6.3 })
    expect(c.body).toEqual({ kg: 72, fat: 14, cm: 180 })
  })
  it('body left out when the player switched it off, or has none', () => {
    expect(teamCardOf({ body: [{ date: '1', kg: 70 }], teamBody: false }, history).body).toBeUndefined()
    expect(teamCardOf({}, history).body).toBeUndefined()
  })
  it('stays under the server size limit with a full log', () => {
    const many = Array.from({ length: 200 }, (_, i) => ({ id: `s${i}`, title: 'A long session title that goes on and on', date: '2026-12-01', minutes: 60, effort: 7.5, load: 450 }))
    expect(JSON.stringify(teamCardOf({}, many)).length).toBeLessThan(9000)
  })
})
