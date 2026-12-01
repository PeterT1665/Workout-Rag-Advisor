// What a friend sees under "See full profile": your sessions this week and your latest match reviews (migration 0016).
// Small on purpose: titles, minutes and kinds, no sets, no body, no notes.
import type { HistoryEntry } from './storage'
import type { MatchReview } from './match'

export type RecentSession = { d: string; k: string; m: number; t: string }
export type RecentMatch = { d: string; us: number; them: number; r: number; g: number; a: number }
export type Recent = { week: RecentSession[]; matches: RecentMatch[] }

const ymd = (d: Date) => d.toLocaleDateString('en-CA')
const kind = (type?: string) => (type === 'gym' || type === 'home' || type === 'recovery' ? type : 'football')

export function recentOf(history: HistoryEntry[], matches: MatchReview[], now = new Date()): Recent {
  const monday = new Date(now)
  monday.setDate(now.getDate() - ((now.getDay() + 6) % 7))
  const from = ymd(monday), to = ymd(now)
  const week = history.filter((h) => !h.deleted && h.date >= from && h.date <= to).slice(-14)
    .map((h) => ({ d: h.date, k: kind(h.type), m: Math.round(h.minutes), t: h.title.slice(0, 40) }))
  const recent = matches.slice().sort((a, b) => b.date.localeCompare(a.date)).slice(0, 8)
    .map((m) => ({ d: m.date, us: m.us, them: m.them, r: Math.round(m.rating * 10) / 10, g: m.goals ?? 0, a: m.assists ?? 0 }))
  return { week, matches: recent }
}

// Back to log entries, so the week chart can draw a friend's week like your own.
export const weekEntries = (r?: Partial<Recent> | null): HistoryEntry[] =>
  (r?.week ?? []).map((s) => ({ id: s.k, title: s.t, date: s.d, minutes: s.m, type: s.k }))
