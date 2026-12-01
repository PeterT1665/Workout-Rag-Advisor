import { describe, expect, it } from 'vitest'
import { recentOf, weekEntries } from './recent'
import type { HistoryEntry } from './storage'
import type { MatchReview } from './match'

const h = (date: string, type: string, minutes = 45): HistoryEntry => ({ id: `${type}-x`, title: `${type} session`, date, minutes, type })
const m = (date: string, us: number, them: number): MatchReview => ({ date, us, them, minutes: 90, position: 'ST', goals: 1, assists: 0, rating: 7.25 } as unknown as MatchReview)

describe('recentOf', () => {
  const now = new Date(2026, 11, 3) // Thursday 3 Dec
  it('keeps only this week, Monday to today, without deleted ones', () => {
    const r = recentOf([h('2026-11-30', 'gym'), h('2026-11-29', 'football'), h('2026-12-02', 'home'), { ...h('2026-12-01', 'gym'), deleted: true }], [], now)
    expect(r.week.map((s) => [s.d, s.k])).toEqual([['2026-11-30', 'gym'], ['2026-12-02', 'home']])
  })
  it('latest 8 matches, newest first, rating to one decimal', () => {
    const ms = Array.from({ length: 10 }, (_, i) => m(`2026-10-${String(i + 10)}`, 2, 1))
    const r = recentOf([], ms, now)
    expect(r.matches).toHaveLength(8)
    expect(r.matches[0].d).toBe('2026-10-19')
    expect(r.matches[0].r).toBe(7.3)
  })
  it('turns back into log entries for the week chart', () => {
    expect(weekEntries(recentOf([h('2026-12-01', 'recovery', 20)], [], now))[0]).toMatchObject({ date: '2026-12-01', minutes: 20, type: 'recovery' })
    expect(weekEntries(null)).toEqual([])
  })
})
