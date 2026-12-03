import { useState } from 'react'
import { Sheet } from '../components/Sheet'
import { LiftsEditor } from '../components/LiftsEditor'
import { LiftSummary, effortWord } from '../components/LiftSummary'
import { Button } from '../components/ui'
import { bestsFrom, planLifts, scoreLifts, type LiftLog } from '../lib/lifts'
import { editHistory, loadHistory, type HistoryEntry } from '../lib/storage'
import { templateFor, toSession } from '../lib/library'
import { bodyWeight } from '../lib/body'
import { NO_COUNTS, TallyBox, countsOf, kindsOf, tallyOf, type Kinds } from './FullTime'
import { syncEnabled } from '../lib/sync'
import { cachedTeams, postSession } from '../lib/teams'
import { useDayPhotos } from '../lib/dayPhotos'
import { t } from '../i18n'

// One logged session: minutes, effort, load, and every set. Sets and effort can be added or fixed later.
export function SessionSheet({ entry, date, onClose, onSaved, onDelete }: { entry: HistoryEntry; date: string; onClose: () => void; onSaved: () => void; onDelete?: () => void }) {
  const all = loadHistory()
  const at = all.findIndex((x) => x === entry || (x.date === entry.date && x.id === entry.id && x.minutes === entry.minutes && x.title === entry.title))
  const prior = bestsFrom(all.slice(0, Math.max(0, at)), entry.bw)
  const scored = entry.rpe ? scoreLifts(entry.lifts ?? [], entry.rpe, prior, entry.bw) : { lifts: [], measured: null }
  // sets to add: what was logged, or the session's plan filled in with your earlier numbers
  const tpl = templateFor(entry.id)
  const planned = () => (entry.lifts?.length ? entry.lifts : tpl ? planLifts(toSession(tpl), all.slice(0, Math.max(0, at))) : [])
  const [editing, setEditing] = useState(false)
  const [lifts, setLifts] = useState<LiftLog[]>(planned)
  const [rpe, setRpe] = useState<number | null>(entry.rpe ?? null)
  const canLog = lifts.length > 0
  // football: the counters (shots on target, dribbles, wall passes, juggles) can be added or fixed like a gym session's sets
  const kinds: Kinds | null = entry.type === 'football' ? (() => { const k = tpl ? kindsOf(toSession(tpl)) : null; return k && Object.values(k).some(Boolean) ? k : { shooting: true, dribbling: true, passing: true, juggling: true } })() : null
  const [counts, setCounts] = useState(() => (entry.tally ? countsOf(entry.tally) : NO_COUNTS))
  const t0 = entry.tally, hasCounts = !!t0 && Object.values(t0).some(Boolean)

  const save = () => {
    if (!rpe) return
    editHistory(entry, { rpe, lifts, bw: entry.bw ?? bodyWeight(), ...(kinds ? { tally: tallyOf(counts) ?? {} } : {}) })
    onSaved()
  }

  return (
    <Sheet label={t(entry.title)} onClose={onClose}>
      <p className="m-0 text-sm text-muted">{date}</p>
      <h2 className="m-0 mt-1 font-display text-2xl uppercase leading-tight">{t(entry.title)}</h2>

      {!editing ? (
        <>
          <dl className="m-0 mt-4 grid grid-cols-3 divide-x divide-white/10 rounded-[18px] bg-surface-2 py-3">
            {[[t('Minutes'), String(entry.minutes)], [t('Effort'), entry.effort ? entry.effort.toFixed(1) : entry.rpe ? String(entry.rpe) : '–'], [t('Load'), entry.load ? String(entry.load) : '–']].map(([k, v]) => (
              <div key={k} className="px-4">
                <dd className="m-0 font-display text-2xl tabular-nums">{v}</dd>
                <dt className="mt-0.5 text-xs text-muted">{k}</dt>
              </div>
            ))}
          </dl>
          {entry.rpe && scored.measured !== null && (
            <p className="m-0 mt-2 text-sm text-muted">{t('Effort {e}: you said {rpe}, your sets say {m}.', { e: entry.effort ?? entry.rpe, rpe: entry.rpe, m: scored.measured })}</p>
          )}
          {scored.lifts.length > 0 && <div className="mt-4"><LiftSummary lifts={scored.lifts} /></div>}
          {hasCounts && (
            <ul className="m-0 mt-4 grid list-none grid-cols-3 gap-2 p-0 text-center">
              {([[t('On target'), t0?.shots ? `${t0.onTarget ?? 0}/${t0.shots}` : ''], [t('In a corner'), t0?.corners], [t('Clean dribbles'), t0?.dribbles], [t('Wall passes'), t0?.passes], [t('Juggles'), t0?.juggles]] as [string, string | number | undefined][]).filter(([, v]) => v).map(([k, v]) => (
                <li key={k} className="rounded-2xl bg-surface-2 px-2 py-2.5"><span className="block font-display text-lg tabular-nums leading-tight">{v}</span><span className="block text-[11px] text-muted">{k}</span></li>
              ))}
            </ul>
          )}
          {!entry.rpe && <p className="m-0 mt-4 text-sm text-muted">{t('No check-in for this session yet.')}</p>}
          {(canLog || !entry.rpe || kinds) && (
            <Button block className="mt-4" onClick={() => setEditing(true)}>
              {entry.lifts?.length ? t('Edit sets and effort') : canLog ? t('Add your sets') : kinds ? (hasCounts ? t('Edit counts and effort') : t('Add your counts')) : t('Add your effort')}
            </Button>
          )}
          <PostToTeams entry={entry} />
          <Button block variant="ghost" className="mt-2" onClick={onClose}>{t('Close')}</Button>
          {onDelete && <button onClick={onDelete} className="mt-1 min-h-11 w-full text-sm font-semibold text-muted">{t('Delete from log')}</button>}
        </>
      ) : (
        <>
          {canLog && <>
            <h3 className="m-0 mt-5 mb-2 font-semibold">{t('Your sets')}</h3>
            <LiftsEditor lifts={lifts} onChange={setLifts} />
          </>}
          {kinds && <>
            <h3 className="m-0 mt-5 mb-2 font-semibold">{t('Your drills')}</h3>
            <TallyBox counts={counts} kinds={kinds} onChange={setCounts} />
          </>}
          <h3 className="m-0 mt-5 mb-2 font-semibold">{t('How hard was the whole session?')}{rpe ? <span className="ml-2 font-normal text-muted">{effortWord(rpe)}</span> : null}</h3>
          <div className="grid grid-cols-5 gap-2">
            {Array.from({ length: 10 }, (_, i) => i + 1).map((n) => (
              <button key={n} onClick={() => setRpe(n)} aria-pressed={rpe === n} aria-label={t('Effort {n}', { n })}
                className={`h-12 rounded-2xl font-display text-lg tabular-nums active:scale-[0.94] ${rpe === n ? 'bg-[var(--red)] text-white' : 'bg-white/10'}`}>
                {n}
              </button>
            ))}
          </div>
          <Button block className="mt-5" disabled={!rpe} onClick={save}>{t('Save')}</Button>
          <Button block variant="ghost" className="mt-2" onClick={() => setEditing(false)}>{t('Cancel')}</Button>
        </>
      )}
    </Sheet>
  )
}

// Post a logged session to a team feed later (when it wasn't posted at Full time). One button per team.
function PostToTeams({ entry }: { entry: HistoryEntry }) {
  const teams = syncEnabled() ? cachedTeams() : []
  const photos = useDayPhotos()
  const [state, setState] = useState<Record<string, 'busy' | 'done' | 'failed'>>({})
  if (!teams.length) return null
  const post = async (id: string) => {
    setState((s) => ({ ...s, [id]: 'busy' }))
    const url = photos[`${entry.date}_${entry.id}`] ?? photos[entry.date]
    const blob = url ? await fetch(url).then((r) => r.blob()).catch(() => null) : null
    const ok = await postSession([id], entry, blob)
    setState((s) => ({ ...s, [id]: ok ? 'done' : 'failed' }))
  }
  return (
    <div className="mt-2 flex flex-col gap-2">
      {teams.map((x) => {
        const st = state[x.id]
        return (
          <Button key={x.id} block variant="ghost" className="bg-surface-2" disabled={st === 'busy' || st === 'done'} onClick={() => void post(x.id)}>
            {st === 'done' ? t('Posted to {team} ✓', { team: x.name }) : st === 'failed' ? t("Couldn't post. Try again") : t('Post to {team}', { team: x.name })}
          </Button>
        )
      })}
    </div>
  )
}
