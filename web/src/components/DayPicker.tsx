import { Button, Pill, Tag } from './ui'
import { SheetPanel } from './Sheet'
import { useSheet } from '../lib/useSheet'
import { isMine } from '../lib/library'
import { DAYS } from '../lib/weekplan'
import { sessionMinutes } from '../lib/logic'
import { changeOf, pickInto, type DayChange } from '../lib/weekChanges'
import type { Session } from '../lib/types'
import { t } from '../i18n'

const GROUPS = () => [
  { type: 'football', label: t('Football') }, { type: 'gym', label: t('Gym') }, { type: 'home', label: t('Home (no gym)') }, { type: 'recovery', label: t('Recovery') },
]
const kindLabel = (type: string) => ({ football: t('Football'), gym: t('Gym'), home: t('Home'), recovery: t('Recovery') })[type] ?? type

// A day of the week, like a small Sessions page: what the day holds now on top (red outline, × to take one off), Build a
// session, then every session. Tapping one puts it in its place: football swaps the football session, gym (or home,
// recovery) the other one; on a day that allows two it's added if that place is free. The sheet stays open so you see
// the day change; drag it down when you're done.
export function DayPicker({ day, md, current, changed, allowTwo, library, onPick, onBuild, onClose }: {
  day: number
  md: string | null
  current: Session[] // what the day holds now (planned, or picked by hand)
  changed: boolean // picked by hand (Back to plan shows)
  allowTwo: boolean // football and gym on the same day (Settings → Training)
  library: Session[]
  onPick: (change: DayChange | null) => void
  onBuild?: () => void
  onClose: () => void
}) {
  useSheet(onClose)
  const mine = library.filter((s) => isMine(s.id))
  const groups = GROUPS().map((g) => ({ ...g, items: library.filter((s) => !isMine(s.id) && s.type === g.type) })).filter((g) => g.items.length)
  const on = new Set(current.map((s) => s.id))
  const pick = (s: Session) => onPick(changeOf(pickInto(current, s, allowTwo)))
  const row = (s: Session) => (
    <li key={s.id}>
      <button onClick={() => pick(s)} aria-pressed={on.has(s.id)}
        className={`flex min-h-14 w-full items-center gap-3 rounded-[16px] px-4 py-2.5 text-left transition-transform duration-150 ease-snap active:scale-[0.98] ${on.has(s.id) ? 'bg-surface-2 ring-1 ring-red' : 'bg-surface-2'}`}>
        <span className="min-w-0 flex-1">
          <span className="block font-display text-sm uppercase leading-tight">{t(s.title)}</span>
          <span className="mt-0.5 block font-display text-xs tabular-nums text-muted">{t('{n} min', { n: sessionMinutes(s) })}</span>
        </span>
        <Tag accent={s.type === 'football'}>{kindLabel(s.type)}</Tag>
      </button>
    </li>
  )
  return (
    <div className="fixed inset-0 z-50 flex items-end justify-center" role="dialog" aria-modal="true" aria-label={t('Change {day}', { day: DAYS[day] })}>
      <button aria-label={t('Close')} className="absolute inset-0 bg-black/60" onClick={onClose} />
      <SheetPanel onClose={onClose} className="max-h-[86dvh] px-5 pt-8 pb-[max(20px,env(safe-area-inset-bottom))]">
        <div className="flex items-baseline justify-between gap-3">
          <h2 className="m-0 font-display text-2xl uppercase">{DAYS[day]}</h2>
          {md && <span className={`font-display text-xs uppercase ${md === 'MD' ? 'text-red-ink' : 'text-muted'}`}>{md}</span>}
        </div>
        {md === 'MD-1' && <p className="m-0 mt-2"><Pill tone="red">{t('Day before a game: keep it light')}</Pill></p>}

        <section aria-label={t('On this day')} className="mt-3">
          {current.length ? (
            <ul className="m-0 flex list-none flex-col gap-1.5 p-0">
              {current.map((s) => (
                <li key={s.id} className="flex min-h-14 items-center gap-3 rounded-[16px] py-2 pr-1.5 pl-4 ring-2 ring-red">
                  <span className="min-w-0 flex-1">
                    <span className="block font-display text-sm uppercase leading-tight">{t(s.title)}</span>
                    <span className="mt-0.5 block font-display text-xs tabular-nums text-muted">{t('{n} min', { n: sessionMinutes(s) })}</span>
                  </span>
                  <Tag accent={s.type === 'football'}>{kindLabel(s.type)}</Tag>
                  <button onClick={() => onPick(changeOf(current.filter((x) => x.id !== s.id)))} aria-label={t('Take {title} off this day', { title: t(s.title) })}
                    className="grid h-10 w-10 shrink-0 place-items-center rounded-full text-xl text-muted active:scale-90">×</button>
                </li>
              ))}
            </ul>
          ) : <p className="m-0 flex min-h-14 items-center rounded-[16px] px-4 font-display text-sm uppercase text-muted ring-1 ring-ink/15">{t('Rest')}</p>}
          <p className="m-0 mt-2 text-xs text-muted">
            {allowTwo ? t('Tap a session: football swaps the football one, gym the gym one, or it’s added if that spot is free.') : t('Tap a session to swap it in. “Football and gym on the same day” is off (Week screen).')}
          </p>
          <div className="mt-2 flex gap-2">
            <Button variant="ghost" size="sm" className="bg-surface-2" onClick={() => onPick({ rest: true })}>{t('Rest')}</Button>
            {changed && <Button variant="ghost" size="sm" className="bg-surface-2" onClick={() => onPick(null)}>{t('Back to plan')}</Button>}
          </div>
        </section>

        {onBuild && <Button block className="mt-5" onClick={onBuild}>{t('+ Build a session')}</Button>}

        {mine.length > 0 && <>
          <h3 className="mt-5 mb-2 font-display text-sm uppercase">{t('My sessions')}</h3>
          <ul className="m-0 flex list-none flex-col gap-1.5 p-0">{mine.map(row)}</ul>
        </>}
        {groups.map((g) => (
          <section key={g.type}>
            <h3 className="mt-5 mb-2 font-display text-sm uppercase">{g.label}</h3>
            <ul className="m-0 flex list-none flex-col gap-1.5 p-0">{g.items.map(row)}</ul>
          </section>
        ))}
        <Button block variant="ghost" className="mt-5 bg-surface-2" onClick={onClose}>{t('Done')}</Button>
      </SheetPanel>
    </div>
  )
}
