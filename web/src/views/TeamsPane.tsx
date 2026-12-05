import { useCallback, useEffect, useState } from 'react'
import { Button, SectionHead, Toggle } from '../components/ui'
import { FlipPhotoCard, PhotoFace } from '../components/SessionCard'
import { Sheet } from '../components/Sheet'
import { effortWord } from '../components/LiftSummary'
import { getProfile, setProfile, useProfile } from '../lib/profile'
import { avatarUrls, type TeamProfile } from '../lib/team'
import {
  CODE, cleanCode, createTeam, deletePost, feed, joinTeam, leaveTeam, members, myTeams, newCode, removeMember, postPhotoUrls, cachedTeams, keepTeams, publishTeamCard, setRole, teamCardOf,
  type Member, type Post, type PostStat, type Team,
} from '../lib/teams'
import { Avatar, FriendSheet } from './TeamView'
import { loadHistory } from '../lib/storage'
import { locale, t } from '../i18n'

// Teams (Batch C): your teams, create one (name; you're the coach or a player) or join with a code. A team opens to its
// feed (sessions people posted at Full time) and its members (coaches first; the creator can make someone a coach;
// coaches remove players and get a new code).

export function TeamsPane({ myId }: { myId: string }) {
  const [list, setList] = useState<Team[]>(cachedTeams)
  const [loaded, setLoaded] = useState(false)
  const [offline, setOffline] = useState(false)
  const [open, setOpen] = useState<Team | null>(null)
  const [adding, setAdding] = useState<'create' | 'join' | null>(null)

  const refresh = useCallback(async (): Promise<Team[]> => {
    let l: Team[] = []
    try { l = await myTeams(); setList(l); keepTeams(l); setOffline(false) } catch { setOffline(true) }
    setLoaded(true)
    return l
  }, [])
  const added = async (id: string) => {
    setAdding(null)
    const l = await refresh()
    void publishTeamCard(teamCardOf(getProfile(), loadHistory())) // new teammates see it now, not at the next publish
    setOpen(l.find((x) => x.id === id) ?? null)
  }
  useEffect(() => { void refresh() }, [refresh]) // eslint-disable-line react-hooks/set-state-in-effect

  if (open) return <TeamScreen team={open} myId={myId} onBack={() => { setOpen(null); void refresh() }} onLeft={() => { setOpen(null); void refresh() }} />

  return (
    <>
      {offline && <p className="m-0 mt-4 text-sm text-muted">{t("You're offline. Teams needs a connection.")}</p>}
      {list.length > 0 && (
        <ul className="m-0 mt-4 flex list-none flex-col gap-2 p-0" aria-label={t('Your teams')}>
          {list.map((x) => (
            <li key={x.id}>
              <button onClick={() => setOpen(x)} className="flex min-h-16 w-full items-center gap-3 rounded-[20px] bg-surface px-4 py-3 text-left active:scale-[0.99]">
                <TeamBadge name={x.name} />
                <span className="min-w-0 flex-1">
                  <span className="block truncate font-display text-base uppercase">{x.name}</span>
                  <span className="text-sm text-muted">{x.role === 'coach' ? t('Coach') : t('Player')}</span>
                </span>
                <span aria-hidden="true" className="text-muted">›</span>
              </button>
            </li>
          ))}
        </ul>
      )}
      {loaded && !list.length && !offline && (
        <section className="mt-4 rounded-[24px] bg-surface p-4">
          <h2 className="m-0 font-display text-base uppercase">{t('Train as a team')}</h2>
          <p className="m-0 mt-1 text-sm text-muted">{t('Make a team for your club or your mates, or join one with its code. Teammates see each other’s sessions in the team feed.')}</p>
        </section>
      )}
      <div className="mt-4 grid grid-cols-2 gap-2">
        <Button variant={adding === 'create' ? 'primary' : 'ghost'} className={adding === 'create' ? '' : 'bg-surface'} onClick={() => setAdding(adding === 'create' ? null : 'create')}>{t('Create a team')}</Button>
        <Button variant={adding === 'join' ? 'primary' : 'ghost'} className={adding === 'join' ? '' : 'bg-surface'} onClick={() => setAdding(adding === 'join' ? null : 'join')}>{t('Join with a code')}</Button>
      </div>
      {adding === 'create' && <CreateForm onDone={added} />}
      {adding === 'join' && <JoinForm onDone={added} />}
    </>
  )
}

function TeamBadge({ name }: { name: string }) {
  const initials = name.split(/\s+/).filter(Boolean).slice(0, 2).map((w) => w[0]).join('').toUpperCase()
  return <span aria-hidden="true" className="grid h-11 w-11 shrink-0 place-items-center rounded-[14px] bg-red font-display text-sm text-on-red">{initials}</span>
}

const field = 'min-h-12 w-full min-w-0 rounded-2xl bg-surface-2 px-3 text-[16px] text-ink placeholder:text-muted'

function CreateForm({ onDone }: { onDone: (id: string) => void }) {
  const [name, setName] = useState('')
  const [coach, setCoach] = useState<boolean | null>(null)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)
  const ok = name.trim().length >= 2 && coach !== null
  return (
    <form className="rise mt-3 rounded-[24px] bg-surface p-4" onSubmit={async (e) => {
      e.preventDefault()
      if (!ok) return
      setBusy(true)
      const r = await createTeam(name, coach!)
      setBusy(false)
      if (r.ok) onDone(r.team.id)
      else setMsg(r.why === 'too-many' ? t('You can create up to 10 teams.') : r.why === 'invalid' ? t('2–40 characters.') : t("Couldn't save. Check your connection."))
    }}>
      <label htmlFor="team-name" className="block text-sm text-muted">{t('Team name')}</label>
      <input id="team-name" value={name} maxLength={40} onChange={(e) => { setName(e.target.value); setMsg(null) }} placeholder={t('e.g. Sunday FC')} className={`${field} mt-1`} />
      <p className="m-0 mt-4 text-sm text-muted">{t('In this team you are')}</p>
      <div className="mt-1 grid grid-cols-2 gap-2">
        {([[true, t('The coach')], [false, t('A player')]] as const).map(([v, label]) => (
          <button key={label} type="button" onClick={() => setCoach(v)} aria-pressed={coach === v}
            className={`min-h-12 rounded-2xl text-sm font-semibold ${coach === v ? 'bg-red text-on-red' : 'bg-surface-2'}`}>{label}</button>
        ))}
      </div>
      {msg && <p className="m-0 mt-2 text-sm text-red-ink">{msg}</p>}
      <Button type="submit" block className="mt-4" disabled={!ok || busy}>{busy ? t('Saving…') : t('Create team')}</Button>
    </form>
  )
}

function JoinForm({ onDone }: { onDone: (id: string) => void }) {
  const [code, setCode] = useState('')
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)
  const c = cleanCode(code)
  return (
    <form className="rise mt-3 rounded-[24px] bg-surface p-4" onSubmit={async (e) => {
      e.preventDefault()
      if (!CODE.test(c)) return
      setBusy(true)
      const r = await joinTeam(c)
      setBusy(false)
      if (r.ok) onDone(r.team.id)
      else setMsg(r.why === 'not-found' ? t('No team with that code.') : r.why === 'full' ? t('That team is full (60 players).') : t("Couldn't join. Check your connection."))
    }}>
      <label htmlFor="team-code" className="block text-sm text-muted">{t('Team code (6 letters and numbers)')}</label>
      <input id="team-code" value={code} onChange={(e) => { setCode(e.target.value.toUpperCase().slice(0, 7)); setMsg(null) }} placeholder="ABC234" /* i18n-ignore: a code, not words */
        autoCapitalize="characters" autoCorrect="off" spellCheck={false} className={`${field} mt-1 text-center font-display tracking-[0.3em]`} />
      {msg && <p className="m-0 mt-2 text-sm text-red-ink">{msg}</p>}
      <Button type="submit" block className="mt-4" disabled={!CODE.test(c) || busy}>{busy ? t('Joining…') : t('Join team')}</Button>
    </form>
  )
}

// ---------- one team ----------
type Ratios = { [src: string]: number } // photo width / height
type TeamViewData = { posts: Post[]; people: Member[]; urls: Record<string, string>; ratios: Ratios }
const seen = new Map<string, TeamViewData>() // last view of each team opened this visit

// Loads every picture before the screen shows (at most 4 s, then it shows anyway) and keeps each photo's shape.
function loadAll(srcs: string[]): Promise<Record<string, number>> {
  const ratios: Ratios = {}
  const one = (src: string) => new Promise<void>((res) => {
    const img = new Image()
    img.onload = () => { if (img.naturalHeight) ratios[src] = img.naturalWidth / img.naturalHeight; res() }
    img.onerror = () => res()
    img.src = src
  })
  return Promise.race([Promise.all(srcs.map(one)), new Promise((r) => setTimeout(r, 4000))]).then(() => ratios)
}
function TeamScreen({ team, myId, onBack, onLeft }: { team: Team; myId: string; onBack: () => void; onLeft: () => void }) {
  const [tab, setTab] = useState<'feed' | 'members'>('feed')
  // everything the screen shows arrives together (posts, members, photo links, photos loaded and measured), so nothing
  // pops in late; a team opened before shows its last view straight away while it updates
  const [view, setView] = useState<TeamViewData | null>(() => seen.get(team.id) ?? null)
  const posts = view?.posts ?? null, people = view?.people ?? null, urls = view?.urls ?? {}
  const setPosts = (f: (p: Post[]) => Post[]) => setView((v) => (v ? { ...v, posts: f(v.posts) } : v))
  const [openP, setOpenP] = useState<TeamProfile | null>(null)
  const [note, setNote] = useState<string | null>(null)
  const [code, setCode] = useState(team.code)
  const creator = team.created_by === myId
  const meProfile = useProfile()

  const refresh = useCallback(async () => {
    try {
      const [p, m] = await Promise.all([feed(team.id), members(team.id)])
      const [a, ph] = await Promise.all([
        avatarUrls([...p.map((x) => x.author?.avatar_path ?? null), ...m.map((x) => x.profile?.avatar_path ?? null)]),
        postPhotoUrls(p.map((x) => x.photo_path)),
      ])
      const all = { ...a, ...ph }
      const ratios = await loadAll(Object.values(all))
      const v = { posts: p, people: m, urls: all, ratios }
      seen.set(team.id, v); setView(v)
    } catch { setView((x) => x ?? { posts: [], people: [], urls: {}, ratios: {} }) }
  }, [team.id])
  useEffect(() => { void refresh() }, [refresh]) // eslint-disable-line react-hooks/set-state-in-effect

  const say = (s: string) => { setNote(s); setTimeout(() => setNote((n) => (n === s ? null : n)), 2600) }
  // Invite: the code goes on the clipboard, a small note says so (no share sheet)
  const share = async () => {
    try { await navigator.clipboard.writeText(code) } catch { /* the note still shows the code */ }
    say(t('Code {code} copied. Send it to your teammates.', { code }))
  }
  const roleOf = (id: string) => people?.find((x) => x.user_id === id)?.role
  const coach = (roleOf(myId) ?? team.role) === 'coach'
  // a coach removes players; the creator removes coaches too; nobody removes the creator
  const canRemove = (m: Member) => m.user_id !== myId && m.user_id !== team.created_by && (creator || (coach && m.role === 'player'))
  const fresh = async () => {
    if (!confirm(t('Get a new team code? The old one stops working, so only people you send the new one to can join.'))) return
    const c = await newCode(team.id)
    if (c) { setCode(c); say(t('New code: {code}. The old one no longer works.', { code: c })) } else say(t("Couldn't save. Check your connection."))
  }
  const remove = async (m: Member, name: string) => {
    if (!confirm(t('Remove {name} from {team}? Their posts leave the team feed.', { name, team: team.name }))) return
    if (await removeMember(team.id, m.user_id)) { setView((v) => (v ? { ...v, people: v.people.filter((x) => x.user_id !== m.user_id), posts: v.posts.filter((x) => x.user_id !== m.user_id) } : v)); void refresh() }
    else say(t("Couldn't save. Check your connection."))
  }

  return (
    <>
      <div className="mt-4 flex items-center gap-2">
        <button onClick={onBack} aria-label={t('Back')} className="grid h-9 w-9 shrink-0 place-items-center rounded-full bg-surface-2 text-lg active:scale-95">‹</button>
        <h2 className="m-0 min-w-0 flex-1 truncate font-display text-xl uppercase">{team.name}</h2>
      </div>
      <div className="mt-3 flex min-h-14 items-center gap-1 rounded-[20px] bg-surface pr-1.5 pl-4">
        <button onClick={share} tabIndex={-1} aria-hidden="true" className="min-h-14 min-w-0 flex-1 text-left active:scale-[0.99]">
          <span className="block text-xs text-muted">{t('Team code')}</span>
          <span className="block font-display text-xl tracking-[0.25em]">{code}</span>
        </button>
        {coach && <button onClick={fresh} className="min-h-11 shrink-0 rounded-full px-3 text-sm font-semibold text-muted">{t('New code')}</button>}
        <button onClick={share} className="min-h-11 shrink-0 rounded-full px-3 text-sm font-semibold text-red-ink">{t('Invite')}</button>
      </div>
      <div role="status" aria-live="polite" className={`pointer-events-none fixed inset-x-0 bottom-[calc(112px+env(safe-area-inset-bottom))] z-50 flex justify-center px-4 transition-[opacity,transform] duration-200 ${note ? 'translate-y-0 opacity-100' : 'translate-y-2 opacity-0'}`}>
        {note && <span className="rounded-2xl bg-ink px-4 py-2.5 text-center text-sm font-semibold text-bg shadow-lg">{note}</span>}
      </div>

      <div role="tablist" className="mt-4 grid grid-cols-2 gap-1 rounded-full bg-surface p-1">
        {(['feed', 'members'] as const).map((k) => (
          <button key={k} role="tab" aria-selected={tab === k} onClick={() => setTab(k)}
            className={`min-h-10 rounded-full font-display text-xs uppercase transition-colors duration-150 ${tab === k ? 'bg-red text-on-red' : 'text-muted'}`}>
            {k === 'feed' ? t('Feed') : people ? t('Members · {n}', { n: people.length }) : t('Members')}
          </button>
        ))}
      </div>

      {tab === 'feed' ? (
        posts === null ? <FeedSkeleton /> : posts.length ? (
          <ul className="m-0 mt-4 flex list-none flex-col gap-4 p-0">
            {posts.map((p) => <li key={p.id}><PostCard p={p} mine={p.user_id === myId} coach={roleOf(p.user_id) === 'coach'} urls={urls} ratios={view?.ratios ?? {}}
              onDelete={async () => { if (!confirm(t('Delete this post from the team feed?'))) return; if (await deletePost(p.id, p.photo_path)) setPosts((x) => x.filter((y) => y.id !== p.id)) }} /></li>)}
          </ul>
        ) : <p className="m-0 mt-4 rounded-[20px] bg-surface p-4 text-sm text-muted">{t('Nothing posted yet. Finish a session and post it to the team at Full time.')}</p>
      ) : (
        <>
          <ul className="m-0 mt-4 flex list-none flex-col gap-2 p-0">
            {(people ?? []).map((m) => {
              const pr = m.profile, name = pr ? pr.display_name || pr.username : t('Player')
              const you = m.user_id === myId
              return (
                <li key={m.user_id} className="flex items-center gap-3 rounded-2xl bg-surface-2 px-3 py-2">
                  <button disabled={!pr} onClick={() => pr && setOpenP(pr)} className="flex min-h-11 min-w-0 flex-1 items-center gap-3 text-left">
                    <Avatar url={pr?.avatar_path ? urls[pr.avatar_path] : undefined} name={name} />
                    <span className="min-w-0 flex-1">
                      <span className="line-clamp-2 break-words font-semibold">{you ? t('{name} (you)', { name }) : name} {pr && <span className="text-muted">#{pr.number}</span>}</span>
                      {m.role === 'coach' && <span className="text-xs font-semibold text-red-ink">{t('Coach')}</span>}
                    </span>
                  </button>
                  {creator && !you && (
                    <button onClick={async () => { if (await setRole(team.id, m.user_id, m.role === 'coach' ? 'player' : 'coach')) void refresh() }}
                      className="min-h-10 shrink-0 rounded-full bg-surface px-3 text-xs font-semibold">{m.role === 'coach' ? t('Make player') : t('Make coach')}</button>
                  )}
                  {canRemove(m) && (
                    <button onClick={() => remove(m, name)} aria-label={t('Remove {name} from the team', { name })}
                      className="grid h-10 w-10 shrink-0 place-items-center rounded-full text-xl text-muted active:scale-90">×</button>
                  )}
                </li>
              )
            })}
          </ul>
          <SectionHead title={t('What teammates see')} />
          <div className="rounded-2xl bg-surface px-4 py-1">
            <Toggle id="team-body" label={t('My weight, body fat and height')} checked={meProfile.teamBody !== false} onChange={(v) => setProfile({ ...getProfile(), teamBody: v })} />
          </div>
          <p className="m-0 mt-2 text-xs text-muted">{t('Teammates also see your card, your rating test results and your training log. Friends who aren’t in a team with you don’t.')}</p>
          <button onClick={async () => { if (!confirm(t('Leave {team}?', { team: team.name }))) return; if (await leaveTeam(team.id)) onLeft() }}
            className="mt-6 min-h-11 w-full rounded-full bg-surface text-sm font-semibold text-red-ink">{t('Leave team')}</button>
        </>
      )}
      {openP && <FriendSheet p={openP} photo={openP.avatar_path ? urls[openP.avatar_path] : undefined} you={openP.user_id === myId} friend={false} onClose={() => setOpenP(null)} />}
    </>
  )
}

const STAT_LABEL = (k: PostStat['k']) => ({ effort: t('Effort'), load: t('Load'), target: t('On target'), corners: t('In a corner'), dribbles: t('Clean dribbles'), passes: t('Wall passes'), juggles: t('Juggles') })[k] ?? k
const when = (iso: string) => {
  const d = new Date(iso), days = Math.floor((Date.now() - d.getTime()) / 86400000)
  return days < 1 ? d.toLocaleTimeString(locale(), { hour: 'numeric', minute: '2-digit' }) : d.toLocaleDateString(locale(), { weekday: 'short', day: 'numeric', month: 'short' })
}

function PostCard({ p, mine, coach, urls, ratios, onDelete }: { p: Post; mine: boolean; coach: boolean; urls: Record<string, string>; ratios: Ratios; onDelete: () => void }) {
  const [full, setFull] = useState(false)
  const name = p.author ? p.author.display_name || p.author.username : t('Player')
  const photo = p.photo_path ? urls[p.photo_path] : undefined
  // the card's shape: the photo's own (between 3:4 and 4:3, so the back fits its log), or 4:3 without a photo
  const ratio = photo ? Math.min(4 / 3, Math.max(3 / 4, ratios[photo] ?? 3 / 4)) : 4 / 3
  return (
    <article className="rounded-[24px] bg-surface p-3">
      <header className="mb-3 flex items-center gap-3 px-1">
        <Avatar url={p.author?.avatar_path ? urls[p.author.avatar_path] : undefined} name={name} />
        <span className="min-w-0 flex-1">
          <span className="flex items-center gap-2 font-semibold"><span className="truncate">{name}</span>{coach && <span className="shrink-0 rounded-full bg-red/15 px-2 py-0.5 text-[11px] font-semibold text-red-ink">{t('Coach')}</span>}</span>
          <span className="text-xs text-muted">{when(p.created_at)}</span>
        </span>
        {mine && <button onClick={onDelete} className="min-h-10 shrink-0 px-2 text-xs font-semibold text-muted">{t('Delete')}</button>}
      </header>
      {/* tap the photo: it turns over to the session's numbers, like a streak calendar card; Full workout opens every exercise */}
      <FlipPhotoCard label={t(p.title)} ratio={ratio}
        front={<PhotoFace kind={p.kind} photo={photo} title={t(p.title)} sub={t('{n} min', { n: p.minutes })} ratio={ratio} />}
        back={<PostBack p={p} onFull={() => setFull(true)} />} />
      {full && <PostLog p={p} name={name} onClose={() => setFull(false)} />}
    </article>
  )
}

const statOf = (p: Post, k: PostStat['k']) => p.body?.stats?.find((s) => s.k === k)?.v
const counts = (p: Post) => (p.body?.stats ?? []).filter((s) => s.k !== 'effort' && s.k !== 'load')

// The back of a post: what a streak card's back shows (title, minutes, effort, load, the first few lines), then Full workout.
function PostBack({ p, onFull }: { p: Post; onFull: () => void }) {
  const lines: [string, string][] = [...(p.body?.log ?? []).map((l) => [t(l.n), l.d.split(' · ').pop() ?? ''] as [string, string]), ...counts(p).map((s) => [STAT_LABEL(s.k), s.v] as [string, string])]
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <p className="m-0 line-clamp-2 font-display text-[15px] uppercase leading-tight">{t(p.title)}</p>
      <dl className="m-0 mt-2.5 grid grid-cols-3 divide-x divide-white/10 rounded-[12px] bg-white/[.06] py-1.5 text-center">
        {[[t('Minutes'), String(p.minutes)], [t('Effort'), statOf(p, 'effort') ?? '–'], [t('Load'), statOf(p, 'load') ?? '–']].map(([k, v]) => (
          <div key={k}><dd className="m-0 font-display text-base tabular-nums leading-tight">{v}</dd><dt className="text-[10px] text-white/55">{k}</dt></div>
        ))}
      </dl>
      <dl className="m-0 mt-2 flex min-h-0 flex-1 flex-col overflow-hidden">
        {lines.slice(0, 4).map(([k, v], i) => (
          <div key={i} className="flex items-baseline justify-between gap-2 border-b border-white/10 py-1.5">
            <dt className="min-w-0 truncate text-xs text-white/65">{k}</dt>
            <dd className="m-0 shrink-0 text-xs font-semibold tabular-nums">{v}</dd>
          </div>
        ))}
      </dl>
      <button onClick={(e) => { e.stopPropagation(); onFull() }} className="mt-2 min-h-11 shrink-0 rounded-full bg-[var(--red)] font-display text-xs uppercase tracking-wide text-white active:scale-95">{t('Full workout')}</button>
    </div>
  )
}

// Full workout: every exercise with its sets and how hard it was, like a session in your own training log.
function PostLog({ p, name, onClose }: { p: Post; name: string; onClose: () => void }) {
  const log = p.body?.log ?? [], c = counts(p)
  return (
    <Sheet label={t(p.title)} onClose={onClose}>
      <p className="m-0 text-sm text-muted">{name} · {shortDate(p.day)}</p>
      <h2 className="m-0 mt-1 font-display text-2xl uppercase leading-tight">{t(p.title)}</h2>
      <dl className="m-0 mt-4 grid grid-cols-3 divide-x divide-white/10 rounded-[18px] bg-surface-2 py-3">
        {[[t('Minutes'), String(p.minutes)], [t('Effort'), statOf(p, 'effort') ?? '–'], [t('Load'), statOf(p, 'load') ?? '–']].map(([k, v]) => (
          <div key={k} className="px-4"><dd className="m-0 font-display text-2xl tabular-nums">{v}</dd><dt className="mt-0.5 text-xs text-muted">{k}</dt></div>
        ))}
      </dl>
      {log.length > 0 && (
        <ul className="m-0 mt-4 flex list-none flex-col gap-2 p-0">
          {log.map((l, i) => (
            <li key={i} className="flex items-center gap-3 rounded-[16px] bg-surface-2 px-4 py-3">
              <span className="min-w-0 flex-1">
                <span className="flex items-center gap-2">
                  <span className="truncate font-semibold">{t(l.n)}</span>
                  {l.b && <span className="shrink-0 rounded-full bg-[var(--red)] px-2 py-0.5 text-[11px] font-bold uppercase text-white">{t('New best')}</span>}
                </span>
                <span className="block text-sm text-muted tabular-nums">{l.d}</span>
                {l.i ? <span className="block text-xs text-muted">{t('{p}% of their max', { p: Math.round(l.i * 100) })}</span> : null}
              </span>
              {l.e ? (
                <span className="shrink-0 text-right">
                  <span className="block font-display text-xl leading-none tabular-nums">{l.e.toFixed(1)}</span>
                  <span className="text-xs text-muted">{effortWord(l.e)}</span>
                </span>
              ) : null}
            </li>
          ))}
        </ul>
      )}
      {c.length > 0 && (
        <ul className="m-0 mt-4 grid list-none grid-cols-3 gap-2 p-0 text-center">
          {c.map((s) => <li key={s.k} className="rounded-2xl bg-surface-2 px-2 py-2.5"><span className="block font-display text-lg tabular-nums leading-tight">{s.v}</span><span className="block text-[11px] text-muted">{STAT_LABEL(s.k)}</span></li>)}
        </ul>
      )}
      {!log.length && !c.length && <p className="m-0 mt-4 text-sm text-muted">{t('No sets or counts were logged for this session.')}</p>}
      <Button block variant="ghost" className="mt-4" onClick={onClose}>{t('Close')}</Button>
    </Sheet>
  )
}
const shortDate = (iso: string) => { const [y, m, d] = iso.split('-').map(Number); return new Date(y, m - 1, d).toLocaleDateString(locale(), { weekday: 'short', day: 'numeric', month: 'short' }) }

function FeedSkeleton() {
  return (
    <div aria-busy="true" aria-label={t('Loading the feed…')} className="mt-4 flex flex-col gap-4">
      {[0, 1].map((i) => <span key={i} className="block aspect-[4/5] rounded-[24px] bg-surface animate-pulse motion-reduce:animate-none" />)}
    </div>
  )
}
