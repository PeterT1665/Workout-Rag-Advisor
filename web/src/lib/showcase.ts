// Showcase stats: the 3 to 6 stats a player picks to show friends on their card. Only things the app logs itself, so they can't be
// made up: match goals and assists (from the reviews), the raw results of the rating tests (20 m sprint, broad jump, 5-10-5...),
// gym bests (from logged sets). The six card stats themselves aren't here: friends already see the card.
// The profile keeps the picked keys; the values are worked out here and published as { k, v } (supabase/migrations/0015_showcase.sql).
import { e1rm, isBodyweight, moved } from './lifts'
import { exercise } from './library'
import type { MatchReview } from './match'
import type { HistoryEntry } from './storage'
import type { Profile } from './profile'
import { TESTS, type Stat } from './testday'
import { t } from '../i18n'

export type ShowItem = { k: string; v: string }
export type ShowOption = { k: string; label: string; value: string }
export const SHOWCASE_MIN = 3, SHOWCASE_MAX = 6

// 'sprint' is the old key for the 20 m sprint (kept so earlier picks still work); the other tests are 'test:<stat>'.
const testKey = (stat: Stat) => (stat === 'PAC' ? 'sprint' : `test:${stat}`)
const testOf = (k: string) => TESTS.find((x) => testKey(x.stat) === k)
function testValue(unit: string, n: number): string {
  if (unit === 's') return `${n.toFixed(n < 10 ? 2 : 1)} s`
  if (unit === '/ 10') return `${n}/10`
  return `${n} ${unit}`
}

export function showcaseLabel(k: string): string {
  if (k === 'goals') return t('Goals')
  if (k === 'assists') return t('Assists')
  const test = testOf(k)
  if (test) return test.name
  if (k.startsWith('pr:')) return exercise(k.slice(3))?.name ?? k.slice(3)
  return k
}

// A gym best per exercise: the set with the highest estimated max.
function bestSets(history: HistoryEntry[]) {
  const best = new Map<string, { text: string; score: number }>()
  for (const h of history) {
    if (h.deleted) continue
    for (const l of h.lifts ?? []) for (const s of l.sets) {
      const load = moved(l, s, h.bw)
      if (!load || !s.reps) continue
      if (!l.ex) continue // a lift that isn't a library exercise has no name friends would recognise
      const score = e1rm(load, s.reps), cur = best.get(l.ex)
      if (!cur || score > cur.score) best.set(l.ex, { score, text: isBodyweight(l) && !s.kg ? t('{n} reps', { n: s.reps }) : `${s.kg} kg × ${s.reps}` })
    }
  }
  return best
}

// Every stat this player has data for, so only real ones can be picked.
export function showcaseOptions(history: HistoryEntry[], matches: MatchReview[], p: Partial<Pick<Profile, 'ratings'>>): ShowOption[] {
  const out: ShowOption[] = []
  const goals = matches.reduce((a, m) => a + (m.goals ?? 0), 0), assists = matches.reduce((a, m) => a + (m.assists ?? 0), 0)
  if (matches.length) out.push({ k: 'goals', label: showcaseLabel('goals'), value: String(goals) }, { k: 'assists', label: showcaseLabel('assists'), value: String(assists) })
  // the raw result of each rating test (a skipped test stays off the list)
  for (const x of TESTS) { const n = p.ratings?.raw[x.stat]; if (n) out.push({ k: testKey(x.stat), label: x.name, value: testValue(x.unit, n) }) }
  for (const [ex, b] of [...bestSets(history)].sort((a, b) => b[1].score - a[1].score)) out.push({ k: `pr:${ex}`, label: showcaseLabel(`pr:${ex}`), value: b.text })
  return out
}

// The picked keys as published items, in the order picked; a key without data any more is dropped.
export function resolveShowcase(keys: string[] | undefined, history: HistoryEntry[], matches: MatchReview[], p: Partial<Pick<Profile, 'ratings'>>): ShowItem[] {
  const have = new Map(showcaseOptions(history, matches, p).map((o) => [o.k, o.value]))
  return (keys ?? []).filter((k) => have.has(k)).slice(0, SHOWCASE_MAX).map((k) => ({ k, v: have.get(k)! }))
}
