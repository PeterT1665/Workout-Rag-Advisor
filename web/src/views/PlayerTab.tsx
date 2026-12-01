import { Button, Panel, SectionHead, Title } from '../components/ui'
import { FlipCard } from '../components/FlipCard'
import { nextRatingDue, startingPoint } from '../lib/testday'
import { RatingGuide } from '../components/RatingGuide'
import { cardStatsFor } from '../lib/cardStats'
import { usePersonalImage } from '../lib/personal'
import { setPhoto } from '../lib/photos'
import { CropSheet } from '../components/CropSheet'
import { setProfile, useProfile } from '../lib/profile'
import { useState } from 'react'
import { deleteHistory, loadHistory, type HistoryEntry } from '../lib/storage'
import { counts, minFor } from '../lib/streak'
import { WeekChart, kindOf } from '../components/WeekChart'
import { PhotoFace } from '../components/SessionCard'
import { useDayPhotos } from '../lib/dayPhotos'
import { locale, t } from '../i18n'
import { load, save } from '../lib/storage'
import { loadMatches, resultOf, resultStreaks, type MatchReview } from '../lib/match'
import { RatingBadge } from './MatchReview'
import { FlameIcon } from '../components/icons'
import { BodyPanel } from '../components/BodyPanel'
import { SessionSheet } from './SessionSheet'

const fmtDate = (iso: string) => {
  const [y, m, d] = iso.split('-').map(Number)
  return new Date(y, m - 1, d).toLocaleDateString(locale(), { weekday: 'short', day: 'numeric', month: 'short' })
}

type Side = 'player' | 'matches'

// Record: your player (card, week, training log) and your matches (reviews, ratings, results streaks).
export function PlayerTab({ wide = false, onTestDay, onMatch }: { wide?: boolean; onTestDay?: () => void; onMatch?: (date: string) => void }) {
  const [side, setSideState] = useState<Side>(() => load<Side>('performance:side', 'player'))
  const setSide = (v: Side) => { setSideState(v); save('performance:side', v) }
  return (
    <main className={wide ? 'px-10 pt-10 pb-12' : 'mx-auto max-w-xl px-4 pt-[max(20px,var(--sat))] pb-32'}>
      <Title>{t('Profile')}</Title>
      <div role="tablist" aria-label={t('Profile')} className="mt-3 grid grid-cols-2 rounded-full bg-surface p-1">
        {([['player', t('Player')], ['matches', t('Matches')]] as const).map(([id, label]) => (
          <button key={id} role="tab" aria-selected={side === id} onClick={() => setSide(id)}
            className={`min-h-10 rounded-full font-display text-sm uppercase transition-colors duration-150 ${side === id ? 'bg-red text-on-red' : 'text-muted'}`}>{label}</button>
        ))}
      </div>
      {side === 'player' ? <PlayerSide wide={wide} onTestDay={onTestDay} /> : <MatchesSide onMatch={onMatch} />}
    </main>
  )
}

function MatchesSide({ onMatch }: { onMatch?: (date: string) => void }) {
  const matches = loadMatches().slice().reverse()
  const streaks = resultStreaks(matches)
  const avg = matches.length ? matches.reduce((a, m) => a + m.rating, 0) / matches.length : 0
  const tally = (r: string) => matches.filter((m) => resultOf(m) === r).length
  if (!matches.length) {
    return <Panel className="mt-6"><p className="m-0 font-semibold">{t('No matches yet.')}</p><p className="m-0 mt-1 text-sm text-muted">{t('On a game day, Home asks when you play. After full time you review the match here, and the app rates it.')}</p></Panel>
  }
  return (
    <>
      <div className="mt-5 grid grid-cols-3 gap-2">
        <div className="rounded-[16px] bg-surface p-3">
          <p className="m-0 flex items-center gap-1 font-display text-2xl tabular-nums"><FlameIcon lit={streaks.wins > 0} className="h-5 w-5" />{streaks.wins}</p>
          <p className="m-0 text-xs text-muted">{t('Winning streak')}</p>
        </div>
        <div className="rounded-[16px] bg-surface p-3">
          <p className="m-0 font-display text-2xl tabular-nums">{streaks.unbeaten}</p>
          <p className="m-0 text-xs text-muted">{t('Unbeaten')}</p>
        </div>
        <div className="rounded-[16px] bg-surface p-3">
          <p className="m-0 font-display text-2xl tabular-nums">{avg.toFixed(1)}</p>
          <p className="m-0 text-xs text-muted">{t('Average rating')}</p>
        </div>
      </div>
      <p className="mt-2 text-sm text-muted">{matches.length === 1 ? t('1 game · {w} W · {d} D · {l} L', { w: tally('W'), d: tally('D'), l: tally('L') }) : t('{n} games · {w} W · {d} D · {l} L', { n: matches.length, w: tally('W'), d: tally('D'), l: tally('L') })}</p>
      <SectionHead title={t('Matches')} />
      <ul className="m-0 flex list-none flex-col gap-2 p-0">
        {matches.map((m: MatchReview) => {
          const r = resultOf(m)
          return (
            <li key={m.date}>
              <button onClick={() => onMatch?.(m.date)} className="flex w-full items-center gap-3 rounded-[16px] bg-surface py-3 pr-3 pl-4 text-left active:scale-[0.99]">
                <span className={`grid h-8 w-8 shrink-0 place-items-center rounded-full font-display text-sm ${r === 'W' ? 'bg-[#12a150] text-white' : r === 'L' ? 'bg-[#e2452b] text-white' : 'bg-surface-2'}`}>
                  {r === 'W' ? t('W|win') : r === 'L' ? t('L|loss') : t('D|draw')}
                </span>
                <span className="min-w-0 flex-1">
                  <span className="block font-semibold tabular-nums">{m.us}–{m.them}</span>
                  <span className="text-sm text-muted">{fmtDate(m.date)}{m.goals || m.assists ? ` · ${t('{g} G, {a} A', { g: m.goals, a: m.assists })}` : ''}</span>
                </span>
                <RatingBadge value={m.rating} size="sm" />
              </button>
            </li>
          )
        })}
      </ul>
    </>
  )
}

function PlayerSide({ wide, onTestDay }: { wide: boolean; onTestDay?: () => void }) {
  const bg = usePersonalImage('card.jpg')
  const me = useProfile()
  const stats = cardStatsFor(me)
  const due = nextRatingDue(me.ratings)
  const todayIso = new Date().toLocaleDateString('en-CA')
  const [, setVersion] = useState(0)
  const [cropping, setCropping] = useState<Blob | null>(null)
  const [guide, setGuide] = useState(false)
  const [openEntry, setOpenEntry] = useState<HistoryEntry | null>(null)
  const [full, setFull] = useState(false)
  const photos = useDayPhotos()
  const all = loadHistory()
  const history = all.slice().reverse()
  const remove = (h: HistoryEntry) => {
    if (!confirm(t('Delete "{title}" ({date}, {n} min) from your log?', { title: t(h.title), date: fmtDate(h.date), n: h.minutes }))) return
    deleteHistory(h)
    setOpenEntry(null)
    setVersion((v) => v + 1)
  }
  return (
    <>
      <div className={wide ? 'grid grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)] items-start gap-10' : ''}>
      <div>
      <div className="mx-auto mt-4 w-full max-w-[300px]">
        <FlipCard p={me} stats={stats} photo={bg} />
      </div>
      <p className="mt-4 text-center text-sm text-muted">
        {me.sample ? t('Example ratings.') : me.ratings ? t('Rated {date}. Tap the card for the results.', { date: new Date(me.ratings.date + 'T12:00').toLocaleDateString(locale(), { day: 'numeric', month: 'short' }) }) : t('Not rated yet.')}
        {' · '}
        <label className="cursor-pointer font-semibold text-ink underline decoration-red decoration-2 underline-offset-4">
          {t('Change photo')}
          <input type="file" accept="image/*" className="sr-only" aria-label={t('Change your card photo')}
            onChange={(e) => { const f = e.target.files?.[0]; if (f) setCropping(f); e.target.value = '' }} />
        </label>
      </p>
      {cropping && <CropSheet file={cropping} title={t('Your card photo')} onCancel={() => setCropping(null)} onDone={(b) => { setCropping(null); void setPhoto('card', b) }} />}
      {!me.sample && me.ratings && startingPoint(me) && startingPoint(me)!.date !== me.ratings.date && (
        <p className="mt-2 mb-0 text-center text-sm text-muted">
          <button className="font-semibold text-ink underline decoration-red decoration-2 underline-offset-4"
            onClick={() => setProfile({ ...me, baseRatings: me.ratings, prevRatings: undefined })}>{t('Make this my starting point')}</button>
        </p>
      )}
      {onTestDay && <Button block className="mt-4" onClick={onTestDay}>{!me.ratings ? t('Start rating session') : due && due <= todayIso ? t('Rating session due: start') : t('New rating session')}</Button>}
      <Button block variant="ghost" className="mt-2 bg-black text-white ring-1 ring-white/15 hover:bg-black active:bg-black" onClick={() => setGuide(true)}>{t('How rating works')}</Button>
      {guide && <RatingGuide onClose={() => setGuide(false)} />}
      <SectionHead title={t('Body')} /><BodyPanel />

      </div>
      <div>
      <SectionHead title={t('This week')} />
      <WeekChart history={all} />
      <SectionHead title={t('Training log')} />
      {history.length === 0
        ? <Panel><p className="m-0 text-muted">{t('No sessions yet.')}</p></Panel>
        : <TrainingLog history={history} photos={photos} full={full} onOpen={setOpenEntry} />}
      {history.length > LOG_PREVIEW && (
        <button onClick={() => setFull((f) => !f)} aria-expanded={full}
          className="mt-3 flex min-h-12 w-full items-center justify-between rounded-[16px] bg-surface px-4 text-left text-sm font-semibold active:scale-[0.99]">
          {full ? t('Show less') : t('Full history ({n} sessions)', { n: history.length })}
          <span aria-hidden="true" className={`text-muted transition-transform ${full ? 'rotate-180' : ''}`}>⌄</span>
        </button>
      )}
      {openEntry && <SessionSheet entry={openEntry} date={fmtDate(openEntry.date)} onClose={() => setOpenEntry(null)} onDelete={() => remove(openEntry)} onSaved={() => { setOpenEntry(null); setVersion((v) => v + 1) }} />}
      </div>
      </div>
    </>
  )
}

const LOG_PREVIEW = 4
const monthOf = (iso: string) => { const [y, m] = iso.split('-').map(Number); return new Date(y, m - 1, 1).toLocaleDateString(locale(), { month: 'long', year: 'numeric' }) }

// The training log as square photo cards (the day's photo, darkened). The latest few; Full history shows them all, by month.
function TrainingLog({ history, photos, full, onOpen }: { history: HistoryEntry[]; photos: Record<string, string>; full: boolean; onOpen: (h: HistoryEntry) => void }) {
  const shown = full ? history : history.slice(0, LOG_PREVIEW)
  const groups: [string, HistoryEntry[]][] = []
  for (const h of shown) {
    const m = full ? monthOf(h.date) : ''
    if (groups.length && groups[groups.length - 1][0] === m) groups[groups.length - 1][1].push(h)
    else groups.push([m, [h]])
  }
  return (
    <>
      {groups.map(([m, list]) => (
        <section key={m || 'latest'} aria-label={m || undefined}>
          {m && <h3 className="mt-4 mb-2 text-sm font-semibold text-muted first-letter:uppercase">{m}</h3>}
          <ul className="m-0 grid list-none grid-cols-2 gap-2 p-0">
            {list.map((h, i) => (
              <li key={`${h.date}-${h.id}-${i}`}>
                <button onClick={() => onOpen(h)} className="block w-full active:scale-[0.98]" aria-label={`${t(h.title)}, ${fmtDate(h.date)}`}>
                  <PhotoFace kind={kindOf(h)} photo={photos[`${h.date}_${h.id}`] ?? photos[h.date]} title={t(h.title)} dim={!counts(h)}
                    sub={`${fmtDate(h.date)} · ${t('{n} min', { n: h.minutes })}${h.load ? ` · ${t('load')} ${h.load}` : ''}`}>
                    {!counts(h) && <span className="absolute top-3 right-2.5 rounded-full bg-black/50 px-2 py-0.5 text-[10px] font-semibold">{t("Under {n} min: doesn't count", { n: minFor(h.type) })}</span>}
                  </PhotoFace>
                </button>
              </li>
            ))}
          </ul>
        </section>
      ))}
    </>
  )
}
