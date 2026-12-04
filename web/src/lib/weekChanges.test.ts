import { describe, expect, test } from 'vitest'
import { changeOf, changedSessions, pickInto } from './weekChanges'
import { withChange, type Today } from './today'
import type { Session } from './types'

const S = (id: string, type: string) => ({ id, title: id, type }) as unknown as Session
const fb = S('winger', 'football'), fb2 = S('finishing', 'football'), gym = S('upper', 'gym'), gym2 = S('lower', 'gym'), rec = S('mobility', 'recovery')

describe('a day: one football session and one other', () => {
  test('a session takes its own place', () => {
    expect(pickInto([fb, gym], fb2, true)).toEqual([fb2, gym]) // football swaps football
    expect(pickInto([fb, gym], gym2, true)).toEqual([fb, gym2]) // gym swaps gym
    expect(pickInto([fb, gym], rec, true)).toEqual([fb, rec]) // recovery takes the gym place
  })
  test('added when that place is free and two a day are allowed; football first', () => {
    expect(pickInto([gym], fb, true)).toEqual([fb, gym])
    expect(pickInto([fb], gym, true)).toEqual([fb, gym])
    expect(pickInto([], gym, true)).toEqual([gym])
  })
  test('two a day off: it replaces the day', () => {
    expect(pickInto([fb], gym, false)).toEqual([gym])
  })
  test('picking what is already there changes nothing; taking the last one off is rest', () => {
    expect(pickInto([fb, gym], gym, true)).toEqual([fb, gym])
    expect(changeOf([])).toEqual({ rest: true })
    expect(changeOf([fb, gym])).toEqual({ sessions: ['winger', 'upper'] })
  })
  test('old one-session changes still read', () => {
    expect(changedSessions({ sessionId: 'upper' }, [fb, gym])).toEqual([gym])
  })
})

test('Kick off: the first session, then the second once the first is in the log', () => {
  const t0 = { day: 0, plan: { slots: [] }, slot: null, md: null, session: rec, scheduled: false, nextDay: null } as unknown as Today
  const change = { sessions: ['winger', 'upper'] }
  expect(withChange(t0, change, [fb, gym]).session.id).toBe('winger')
  expect(withChange(t0, change, [fb, gym], ['football']).session.id).toBe('upper')
})
