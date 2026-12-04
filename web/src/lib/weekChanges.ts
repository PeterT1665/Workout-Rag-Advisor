// Manual changes to the week: a day can get any session (recommended or own) or rest, instead of what the
// planner picked. Stored by calendar date so a change only applies to that week. Synced as 'weekPlan'.
import { load, save } from './storage'
import { todayIndex } from './weekplan'
import type { Session } from './types'

// A day holds at most one football session and one other (gym, home or recovery). { sessionId } is the old one-session
// form, still read; new changes are written as { sessions }.
export type DayChange = { sessionId: string } | { sessions: string[] } | { rest: true }
export type WeekChanges = Record<string, DayChange> // key: YYYY-MM-DD

const ymd = (d: Date) => d.toLocaleDateString('en-CA')

// Calendar date of a weekday (0 = Monday) in the current week.
export function dateOfDay(day: number, now = new Date()) {
  const d = new Date(now)
  d.setDate(d.getDate() - todayIndex(now) + day)
  return ymd(d)
}

export const loadWeekChanges = () => load<WeekChanges>('weekPlan', {})

export function saveWeekChange(day: number, change: DayChange | null, now = new Date()) {
  const all = { ...loadWeekChanges() }
  const key = dateOfDay(day, now)
  if (change) all[key] = change
  else delete all[key]
  // keep roughly the last 8 weeks
  const cutoff = ymd(new Date(now.getTime() - 56 * 864e5))
  for (const k of Object.keys(all)) if (k < cutoff) delete all[k]
  save('weekPlan', all)
  return all
}

export function changeFor(day: number, changes: WeekChanges, now = new Date()): DayChange | null {
  return changes[dateOfDay(day, now)] ?? null
}

const idsOf = (c: DayChange | null): string[] => (!c || 'rest' in c ? [] : 'sessions' in c ? c.sessions : [c.sessionId])

// The sessions a change puts on the day (none for rest; a deleted session drops out).
export function changedSessions(change: DayChange | null, all: Session[]): Session[] {
  return idsOf(change).map((id) => all.find((s) => s.id === id)).filter((s): s is Session => !!s)
}
// The first of them (what the Home strip and older callers show).
export const changedSession = (change: DayChange | null, all: Session[]): Session | null => changedSessions(change, all)[0] ?? null

// Each session has a place on the day: football, or the other one (gym, home, recovery).
export const placeOf = (s: Pick<Session, 'type'>) => (s.type === 'football' ? 'football' : 'training')

// Picking a session for a day: it takes its own place (a football session swaps the football one, a gym session the
// gym one); with a free place and two a day allowed it is added; otherwise it replaces the day.
export function pickInto(current: Session[], picked: Session, allowTwo: boolean): Session[] {
  if (current.some((s) => s.id === picked.id)) return current
  const same = current.findIndex((s) => placeOf(s) === placeOf(picked))
  if (same >= 0) return current.map((s, i) => (i === same ? picked : s))
  if (allowTwo && current.length < 2) return placeOf(picked) === 'football' ? [picked, ...current] : [...current, picked]
  return [picked]
}
export const changeOf = (list: Session[]): DayChange => (list.length ? { sessions: list.map((s) => s.id) } : { rest: true })
