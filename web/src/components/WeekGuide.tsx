import { useState } from 'react'
import { Sheet } from './Sheet'
import { Button } from './ui'
import { BallIcon, DumbbellIcon, RollerIcon } from './icons'
import { DAY_ABBR, DAYS, FOCUS_LABEL, matchdayLabel, type Game, type WeekPlan } from '../lib/weekplan'
import { t } from '../i18n'

// The rules the planner follows (where each came from: docs/training-references.md). Short on purpose.
const RULES = () => [
  { title: t('Every gym day has a job'), body: t('What you lift depends on how far the game is.') },
  { title: t('Hard days hard, easy days easy'), body: t('The hardest day is 4 days out. The day after is light.') },
  { title: t('Fresh legs for the game'), body: t('No heavy legs in the last 3 days. The day before is a short activation or rest.') },
  { title: t('Recover first'), body: t('The day after a game is recovery. Training starts again 2 days after.') },
  { title: t('Games carry the football load'), body: t('The more games, the less extra football.') },
]
// What a day is, in a line, and the rule behind it.
function explain(day: number, plan: WeekPlan, games: Game[]): { title: string; body: string } {
  const slots = plan.slots.filter((s) => s.day === day)
  const md = matchdayLabel(day, games)
  if (slots.some((s) => s.kind === 'game')) return { title: t('Game'), body: t('Everything else in the week is built around it.') }
  if (md === 'MD+1') return { title: t('Recovery'), body: t('The day after a game: mobility, hips, hamstrings. No hard training.') }
  if (md === 'MD-1') return { title: t('Day before the game'), body: t('Short and sharp: a few fast touches, a short activation, or rest. Never a hard session.') }
  if (slots.length === 0) return { title: t('Rest'), body: t('You grow while you rest. Sleep, eat, stay loose.') }
  const s = slots[0]
  if (s.kind === 'gym') {
    const rule = md === 'MD-2' ? t('Two days out: upper body power. No heavy legs from here.') : md === 'MD-3' ? t('Three days out: core and injury prevention, kept light on the legs.') : t('Far enough from the game for heavy legs and speed.')
    return { title: s.focus ? t('Gym: {focus}', { focus: FOCUS_LABEL[s.focus] }) : t('Gym'), body: rule }
  }
  if (s.kind === 'football') return { title: t('Football'), body: s.note || t('Ball work, sprints and drills. Harder the further from the game.') }
  return { title: t('Recovery'), body: s.note || t('Mobility and easy movement.') }
}
function kindOf(day: number, plan: WeekPlan): 'game' | 'gym' | 'football' | 'recovery' | 'rest' {
  const slots = plan.slots.filter((s) => s.day === day)
  if (slots.some((s) => s.kind === 'game')) return 'game'
  if (!slots.length) return 'rest'
  const k = slots[0].kind
  return k === 'gym' || k === 'football' ? k : 'recovery'
}
// A strip like "This week" on Home: tap a day for what it is and why.
function DayStrip({ plan, games }: { plan: WeekPlan; games: Game[] }) {
  const [sel, setSel] = useState(() => { const d = (new Date().getDay() + 6) % 7; return d })
  const info = explain(sel, plan, games)
  return (
    <div className="mt-5">
      <div className="grid grid-cols-[repeat(7,minmax(0,1fr))] gap-1.5">
        {DAYS.map((_, day) => {
          const k = kindOf(day, plan), md = matchdayLabel(day, games), on = day === sel
          const cell = 'grid h-14 w-full place-items-center rounded-[14px] '
          return (
            <button key={day} onClick={() => setSel(day)} aria-pressed={on} aria-label={DAY_ABBR[day]} className="text-center active:scale-95">
              <span className="block font-display text-[11px] text-muted">{DAY_ABBR[day]}</span>
              <span className={on ? 'mt-1.5 block rounded-[16px] ring-2 ring-white ring-offset-2 ring-offset-surface' : 'mt-1.5 block'}>
                {k === 'game' && <span className={cell + 'bg-red text-white'}><BallIcon className="h-7 w-7" /></span>}
                {k === 'gym' && <span className={cell + 'bg-surface-2'}><DumbbellIcon className="h-7 w-7" /></span>}
                {k === 'football' && <span className={cell + 'bg-surface-2'}><BallIcon className="h-7 w-7" /></span>}
                {k === 'recovery' && <span className={cell + 'bg-surface-2'}><RollerIcon className="h-7 w-7" /></span>}
                {k === 'rest' && <span className={cell + 'border-[1.5px] border-dashed border-white/15 text-2xl'} aria-hidden="true">💤</span>}
              </span>
              <span className={`mt-1 block h-3 text-[10px] ${md === 'MD' ? 'text-red-ink' : 'text-muted'}`}>{md}</span>
            </button>
          )
        })}
      </div>
      <div className="mt-3 rounded-2xl bg-surface-2 px-4 py-3" aria-live="polite">
        <p className="m-0 font-semibold">{DAYS[sel]} · {info.title}</p>
        <p className="m-0 mt-0.5 text-sm text-muted">{info.body}</p>
      </div>
    </div>
  )
}

export function WeekGuide({ plan, games }: { plan: WeekPlan; games: Game[] }) {
  const [open, setOpen] = useState(false)
  const count = (k: string) => plan.slots.filter((s) => s.kind === k).length
  const summary = [
    count('game') === 1 ? t('1 game') : t('{n} games', { n: count('game') }), t('{n} football', { n: count('football') }),
    t('{n} gym', { n: count('gym') }), t('{n} recovery', { n: count('recovery') }),
  ].join(' · ')
  const warnings = plan.reasons.slice(1)

  return (
    <>
      <button onClick={() => setOpen(true)} aria-haspopup="dialog"
        className="mt-4 flex w-full items-center gap-3 rounded-[16px] bg-surface px-4 py-3 text-left transition-transform duration-150 ease-snap active:scale-[0.98]">
        <span className="min-w-0 flex-1">
          <span className="block font-semibold">{t('How your week works')}</span>
          <span className="block truncate text-sm text-muted">{summary}</span>
        </span>
        {warnings.length > 0 && <span className="h-2 w-2 shrink-0 rounded-full bg-red" aria-label={t('Has notes')} />}
        <span className="shrink-0 text-red-ink" aria-hidden="true">→</span>
      </button>

      {open && (
        <Sheet label={t('How your week works')} onClose={() => setOpen(false)}>
            <h2 className="m-0 font-display text-xl uppercase">{t('How your week works')}</h2>
            <p className="m-0 mt-1 text-sm text-muted">{summary}. {count('game') === 1 ? t('Built around your game, the way pros plan theirs.') : t('Built around your games, the way pros plan theirs.')}</p>

            <DayStrip plan={plan} games={games} />

            {warnings.length > 0 && (
              <div className="mt-4 rounded-2xl border border-red/50 p-3 text-sm">
                {warnings.map((w, i) => <p key={i} className="m-0">{w}</p>)}
              </div>
            )}

            <details className="group mt-5 rounded-2xl bg-surface-2">
              <summary className="flex min-h-12 cursor-pointer list-none items-center justify-between px-4 font-display text-sm uppercase [&::-webkit-details-marker]:hidden">
                {t('The rules')}<span className="text-muted transition-transform duration-150 group-open:rotate-180" aria-hidden="true">▾</span>
              </summary>
              <ul className="m-0 flex list-none flex-col gap-3 px-4 pb-4 pt-1">
                {RULES().map((r) => (
                  <li key={r.title}>
                    <p className="m-0 font-semibold">{r.title}</p>
                    <p className="m-0 mt-0.5 text-sm text-muted">{r.body}</p>
                  </li>
                ))}
              </ul>
            </details>

            <Button block className="mt-5" onClick={() => setOpen(false)}>{t('Got it')}</Button>
        </Sheet>
      )}
    </>
  )
}
