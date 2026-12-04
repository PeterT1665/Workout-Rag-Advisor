// What today looks like: the week plan's slot for today, its session, and the matchday label.
import { buildWeek, type PlanOpts, matchdayLabel, todayIndex, type Game, type GymFocus, type Slot, type WeekPlan } from './weekplan'
import { load, loadHistory, save } from './storage'
import type { Session } from './types'
import { changedSessions, type DayChange } from './weekChanges'
import { dayKindOf } from './library'
import { byGoals } from './fit'
import { MAX_HEADING_SESSIONS_PER_WEEK, MAX_HIGH_VOLUME_SHOOTING_DAYS, hasHeading, hasMaxSpeed, isHighVolumeShooting } from './dayrules'
import type { Goal } from './profile'

// A heading session is allowed when you are cleared and had none in the last 7 days (history is read here, sessions say which had headers).
export function headingAllowed(noHeading: boolean | undefined, all: Session[], history = loadHistory(), now = new Date()) {
  if (noHeading) return false
  const from = new Date(now.getTime() - 7 * 86400000).toLocaleDateString('en-CA')
  return !history.some((h) => h.date >= from && !h.deleted && hasHeading(all.find((s) => s.id === h.id) ?? { blocks: [] } as unknown as Session))
}

// The player's goals (onboarding): sessions that train them come first in each rotation. Set by the app from the profile.
let goals: Goal[] = []
export const setPlanGoals = (g: Goal[] = []) => { goals = g }
// ...and where they play: a football session made for their position comes first; sessions made for other positions are left out.
let positions: string[] = []
export const setPlanPositions = (p: string[] = []) => { positions = p }

// Recommended gym sessions for each job (MD-4+ legs, MD-3 core, MD-2 upper power, MD-1 activation).
export const GYM_FOR: Record<GymFocus, string[]> = {
  strength: ['gym-explosive-lower', 'gym-contrast', 'gym-lower-power', 'gym-explosive', 'gym-single-leg'],
  'upper-power': ['gym-upper-power', 'gym-upper-core'],
  core: ['gym-core-prevention'],
  activation: ['gym-activation'],
}

export const DEFAULT_GAMES: Game[] = [{ day: 2, kind: 'competitive' }] // futsal, Wednesday night
export const loadGames = () => load<Game[]>('games', DEFAULT_GAMES)
export const saveGames = (g: Game[]) => save('games', g)

export type Today = {
  day: number
  plan: WeekPlan
  slot: Slot | null
  md: string | null
  session: Session // what Kick off starts
  scheduled: boolean // true if the session is today's planned one
  done?: boolean // everything planned for today is done (Kick off offers the last one again)
  nextDay: number | null
  changed?: 'session' | 'rest' // the player changed today by hand (Week screen or a session's Do it today)
}

// Whether a heading session may be picked this week (set by the app: not cleared, or one in the last 7 days, means no) and the
// week number, so the recovery day alternates between its sessions.
let headingOk = true
export const setPlanHeading = (ok: boolean) => { headingOk = ok }
let planWeek = 0
const soloFootball = (all: Session[]) => {
  const solo = all.filter((s) => s.type === 'football' && !s.id.includes('partner') && !isSharpOnly(s))
  const mine = solo.filter((s) => s.positions?.some((p) => positions.includes(p)))
  const general = solo.filter((s) => !s.positions)
  // position sessions first (heading sessions after the others), then the general ones
  return [...byGoals(mine.filter((s) => !hasHeading(s)), goals), ...byGoals(mine.filter(hasHeading), goals), ...byGoals(general, goals)].filter((s) => headingOk || !hasHeading(s))
}
// the sharp session for the day before a game is only for that day
const isSharpOnly = (s: Session) => s.id === 'fb-sharp-session'

// The week's football sessions in day order: position first, then the rules (dayrules.ts): the day before a game gets the sharp
// session, at most 3 high-volume shooting days, one heading session, and at least one true max-speed run.
function footballWeek(plan: WeekPlan, all: Session[]): Map<number, Session> {
  const slots = plan.slots.filter((s) => s.kind === 'football').sort((a, b) => a.day - b.day)
  const gameDays = new Set(plan.slots.filter((s) => s.kind === 'game').map((s) => s.day))
  const pool = soloFootball(all)
  const sharp = all.filter(isSharpOnly)
  const picks = new Map<number, Session>()
  let volume = 0, heading = 0
  slots.forEach((slot, k) => {
    if (gameDays.has((slot.day + 1) % 7) && sharp.length) { picks.set(slot.day, sharp[0]); return }
    let pick: Session | undefined
    for (let i = 0; i < pool.length && !pick; i++) {
      const c = pool[(k + i) % pool.length]
      if (isHighVolumeShooting(c) && volume >= MAX_HIGH_VOLUME_SHOOTING_DAYS) continue
      if (hasHeading(c) && heading >= MAX_HEADING_SESSIONS_PER_WEEK) continue
      pick = c
    }
    pick ??= pool[k % pool.length]
    if (!pick) return
    if (isHighVolumeShooting(pick)) volume++
    if (hasHeading(pick)) heading++
    picks.set(slot.day, pick)
  })
  // every week needs a true max-speed run (the gym doesn't build top speed): swap one in on the hardest football day
  if (picks.size && ![...picks.values()].some(hasMaxSpeed)) {
    const speed = pool.find((s) => hasMaxSpeed(s) && !hasHeading(s)) ?? all.find((s) => s.id === 'fb-speed-acceleration' && hasMaxSpeed(s))
    const open = [...slots].reverse().filter((s) => !gameDays.has((s.day + 1) % 7) && picks.get(s.day))
    const hard = open.find((s) => !hasHeading(picks.get(s.day)!)) ?? open[0] // another day first; a heading session may give way if it is the only one
    if (speed && hard) picks.set(hard.day, speed)
  }
  return picks
}

export function sessionForSlot(slot: Slot, plan: WeekPlan, all: Session[]): Session | null {
  if (slot.kind === 'recovery') {
    // ball mastery, easy wall work and juggling alternate with the mobility session, week by week
    const rest = all.filter((s) => s.type === 'recovery')
    const nthRec = plan.slots.filter((x) => x.kind === 'recovery' && x.day < slot.day).length
    return rest[(nthRec + planWeek) % rest.length] ?? null
  }
  // rotate so the week's sessions differ (gym: among days with the same job)
  const nth = plan.slots.filter((s) => s.kind === slot.kind && s.day < slot.day && s.focus === slot.focus).length
  if (slot.kind === 'football') return footballWeek(plan, all).get(slot.day) ?? null
  if (slot.kind === 'gym') {
    const gym = all.filter((s) => s.type === 'gym')
    // in the listed order: the first is the main session for that job
    const pick = (ids: string[]) => ids.map((id) => gym.find((s) => s.id === id)).filter((s): s is Session => !!s)
    // each gym job has its sessions (lib/weekplan.ts gymFor); built-ins first, then rotation
    const pool = byGoals(pick(GYM_FOR[slot.focus ?? 'strength']), goals)
    return (pool.length ? pool : gym)[nth % (pool.length || gym.length)] ?? null
  }
  return null
}

// `doneKinds`: what you've already trained today (football, gym, recovery). A day with football and gym
// moves on to the gym once the football is in the log.
export function planToday(all: Session[], games: Game[], now = new Date(), gym?: number | PlanOpts, doneKinds: string[] = []): Today {
  const day = todayIndex(now)
  planWeek = Math.floor(now.getTime() / (7 * 86400000)) // alternates the recovery session week by week
  const plan = buildWeek(games, typeof gym === 'number' ? { gym } : gym)
  const slots = plan.slots.filter((s) => s.day === day)
  const work = slots.filter((s) => s.kind !== 'game')
  const pending = work.find((s) => !doneKinds.includes(s.kind))
  // a game day is a game day, even when a short recovery follows the game
  const slot = slots.find((s) => s.kind === 'game') ?? pending ?? work[work.length - 1] ?? null
  const todays = slot ? sessionForSlot(slot, plan, all) : null
  const next = plan.slots.find((s) => s.day > day && sessionForSlot(s, plan, all))
  const fallback = (next && sessionForSlot(next, plan, all)) ?? soloFootball(all)[0] ?? all[0]
  return {
    day, plan, slot, md: matchdayLabel(day, games),
    session: todays ?? fallback, scheduled: !!todays, nextDay: next?.day ?? null,
    ...(work.length && !pending && slot?.kind !== 'game' ? { done: true } : {}),
  }
}

// Apply a manual change for today on top of the planner's choice. With two sessions on the day, Kick off moves on to
// the second once the first is in the log (doneKinds, as planToday).
export function withChange(t: Today, change: DayChange | null, library: Session[], doneKinds: string[] = []): Today {
  if (!change) return t
  if ('rest' in change) return { ...t, slot: t.slot?.kind === 'game' ? t.slot : null, scheduled: false, changed: 'rest' }
  const list = changedSessions(change, library)
  const kindDone = (s: Session) => doneKinds.includes(s.type === 'home' ? 'gym' : s.type)
  const s = list.find((x) => !kindDone(x)) ?? list[list.length - 1]
  if (!s) return t
  const kind = dayKindOf(s)
  return { ...t, session: s, scheduled: true, changed: 'session', slot: t.slot?.kind === 'game' ? t.slot : { day: t.day, kind } }
}

// What a day holds now: the hand-picked sessions, or what the planner put there (games and cheering left out).
export function daySessions(day: number, plan: WeekPlan, sessions: Session[], change: DayChange | null, library: Session[]): Session[] {
  if (change) return changedSessions(change, library)
  return plan.slots.filter((s) => s.day === day && s.kind !== 'game').map((s) => sessionForSlot(s, plan, sessions)).filter((s): s is Session => !!s)
}
