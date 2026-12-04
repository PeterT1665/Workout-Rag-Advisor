import { useCallback, useEffect, useState } from 'react'
import { SocialButtons, SocialsSheet } from '../components/SocialsSheet'
import { ShowcaseSheet } from '../components/ShowcaseSheet'
import { showcaseLabel } from '../lib/showcase'
import { SOCIALS, hasSocials } from '../lib/socials'
import { Button, SectionHead, Title } from '../components/ui'
import { motion, useReducedMotion } from 'motion/react'
import { WeekChart } from '../components/WeekChart'
import { weekEntries } from '../lib/recent'
import { FlameIcon } from '../components/icons'
import { Sheet } from '../components/Sheet'
import { CropSheet } from '../components/CropSheet'
import { PlayerCard, overall } from '../components/PlayerCard'
import { cardStatsFor } from '../lib/cardStats'
import { useProfile, type Accent, type Foot, type Position, type Profile } from '../lib/profile'
import { syncEnabled } from '../lib/sync'
import { takeNewFriend } from '../lib/invite'
import { load, save } from '../lib/storage'
import {
  USERNAME, acceptFriend, activity, askFriend, avatarUrls, claimUsername, cleanUsername, findPlayer, friendRequests,
  leaderboard, myTeamProfile, removeFriend, setAvatar, type FoundPlayer, type FriendRequest, type TeamProfile,
} from '../lib/team'
import type { Streak } from '../lib/streak'
import { teamCard, type TeamCard } from '../lib/teams'
import { TESTS, resultText } from '../lib/testday'
import { KindIcon, type CardKind } from '../components/SessionCard'
import { TeamsPane } from './TeamsPane'
import { locale, t } from '../i18n'

// Team: add friends by username + shirt number, accept requests, and a friends leaderboard (streak, then rating).
// Signed-in players only; guests see themselves and an invitation to make an account.
export function TeamView({ streak, onSignUp, onSignIn, onInvite }: { streak: Streak; onSignUp?: () => void; onSignIn?: () => void; onInvite?: () => void }) {
  return syncEnabled() ? <TeamSignedIn streak={streak} onInvite={onInvite} /> : <TeamGuest streak={streak} onSignUp={onSignUp} onSignIn={onSignIn} />
}

function Shell({ children }: { children: React.ReactNode }) {
  return (
    <main className="mx-auto max-w-xl px-4 pt-[max(20px,var(--sat))] pb-32">
      <Title>{t('Friends')}</Title>
      {children}
    </main>
  )
}

function TeamGuest({ streak, onSignUp, onSignIn }: { streak: Streak; onSignUp?: () => void; onSignIn?: () => void }) {
  const me = useProfile()
  const stats = cardStatsFor(me)
  return (
    <Shell>
      <section className="mt-6 rounded-[24px] bg-surface p-4" aria-label={t('Leaderboard')}>
        <h2 className="m-0 mb-3 font-display text-base uppercase">{t('Leaderboard')}</h2>
        <Row rank={1} name={me.name || t('You')} number={me.number} sub={t('You')} streak={streak.days} lit={streak.today} rating={stats ? overall(stats, me.positions) : null} />
      </section>
      <section className="mt-4 rounded-[24px] bg-surface p-4">
        <h2 className="m-0 font-display text-base uppercase">{t('Play with friends')}</h2>
        <p className="m-0 mt-1 text-sm text-muted">{t('Friends needs an account: pick a username, then find friends by username and shirt number.')}</p>
        {onSignIn && <Button block className="mt-3" onClick={onSignIn}>{t('Sign in')}</Button>}
        {onSignUp && <button onClick={onSignUp} className="mt-2 min-h-11 w-full text-sm font-semibold text-muted">{t('New here? Create an account')}</button>}
      </section>
    </Shell>
  )
}

// The last team seen, so opening Team again shows it straight away while it updates quietly (no loading flash,
// no empty leaderboard, nothing jumping). Kept on this phone across restarts; photo links only in memory.
type TeamCache = { mine: TeamProfile; board: TeamProfile[]; requests: FriendRequest[] }
const CACHE = 'team:cache'
let urlMemo: Record<string, string> = {}
const PANE = 'team:pane'
const readCache = (): TeamCache | null => { const c = load<TeamCache | null>(CACHE, null); return c && c.mine && Array.isArray(c.board) && Array.isArray(c.requests) ? c : null }

function TeamSignedIn({ streak, onInvite }: { streak: Streak; onInvite?: () => void }) {
  const me = useProfile()
  const [cached] = useState(readCache)
  const [newFriend, setNewFriend] = useState<string | null>(() => takeNewFriend()) // just added through a QR
  const [mine, setMine] = useState<TeamProfile | null | undefined>(cached?.mine) // undefined: loading
  const [board, setBoard] = useState<TeamProfile[]>(cached?.board ?? [])
  const [requests, setRequests] = useState<FriendRequest[]>(cached?.requests ?? [])
  const [urls, setUrls] = useState<Record<string, string>>(urlMemo)
  const [open, setOpen] = useState<TeamProfile | null>(null)
  const [renaming, setRenaming] = useState(false)
  const [socials, setSocials] = useState(false)
  const [showcase, setShowcase] = useState(false)
  const [offline, setOffline] = useState(false)
  const [pane, setPane] = useState<'friends' | 'teams'>(() => load<'friends' | 'teams'>(PANE, 'friends'))

  const refresh = useCallback(async () => {
    try {
      // everything at once, shown together (photo links included), so the page settles in one step
      const [p, b, r] = await Promise.all([myTeamProfile(), leaderboard(), friendRequests()])
      if (!p) { setMine(null); try { localStorage.removeItem(CACHE) } catch { /* ignore */ } return }
      const u = await avatarUrls([p.avatar_path, ...b.map((x) => x.avatar_path), ...r.map((x) => x.avatar_path)])
      urlMemo = u
      setMine(p); setBoard(b); setRequests(r); setUrls(u); setOffline(false)
      save(CACHE, { mine: p, board: b, requests: r })
    } catch { setOffline(true); setMine((m) => m ?? null) }
  }, [])
  useEffect(() => {
    void refresh() // eslint-disable-line react-hooks/set-state-in-effect
    const t = setInterval(() => { if (document.visibilityState === 'visible') void refresh() }, 60000)
    return () => clearInterval(t)
  }, [refresh])

  if (mine === undefined) return <Shell><TeamSkeleton /></Shell>
  if (offline && !mine) return <Shell><p className="mt-4 text-muted">{t("You're offline. Friends needs a connection.")}</p></Shell>
  if (!mine || renaming) {
    return (
      <Shell>
        <UsernameForm current={mine?.username} profile={me} onDone={() => { setRenaming(false); void refresh() }} onCancel={mine ? () => setRenaming(false) : undefined} />
      </Shell>
    )
  }

  const incoming = requests.filter((r) => r.incoming)
  const outgoing = requests.filter((r) => !r.incoming)
  const switcher = (
    <div role="tablist" aria-label={t('Friends or teams')} className="mt-4 grid grid-cols-2 gap-1 rounded-full bg-surface p-1">
      {(['friends', 'teams'] as const).map((k) => (
        <button key={k} role="tab" aria-selected={pane === k} onClick={() => { setPane(k); save(PANE, k) }}
          className={`min-h-10 rounded-full font-display text-xs uppercase transition-colors duration-150 ${pane === k ? 'bg-red text-on-red' : 'text-muted'}`}>
          {k === 'friends' ? t('Friends') : t('Teams')}{k === 'friends' && incoming.length > 0 ? ` · ${incoming.length}` : ''}
        </button>
      ))}
    </div>
  )
  if (pane === 'teams') return <Shell>{switcher}<TeamsPane myId={mine.user_id} /></Shell>
  return (
    <Shell>
      {switcher}
      <div className="mt-4 flex items-center gap-3">
        <AvatarPicker url={mine.avatar_path ? urls[mine.avatar_path] : undefined} name={mine.display_name || mine.username} onChanged={refresh} />
        <div className="min-w-0 flex-1">
          <p className="m-0 truncate font-semibold">@{mine.username} <span className="text-muted">#{mine.number}</span></p>
        </div>
        <button onClick={() => setRenaming(true)} className="min-h-10 shrink-0 rounded-full bg-surface-2 px-3 text-xs font-semibold">{t('Edit')}</button>
      </div>
      <button onClick={() => setSocials(true)} className="mt-3 flex min-h-11 w-full items-center justify-between rounded-2xl bg-surface px-4 text-left text-sm active:scale-[0.99]">
        <span><span className="font-semibold">{t('Your socials')}</span> <span className="text-muted">{hasSocials(mine.socials) ? Object.keys(mine.socials ?? {}).map((k) => SOCIALS.find((x) => x.id === k)?.label).filter(Boolean).join(', ') : t('Add Instagram, WhatsApp and more so friends can message you')}</span></span>
        <span aria-hidden="true" className="text-muted">›</span>
      </button>
      <button onClick={() => setShowcase(true)} className="mt-2 flex min-h-11 w-full items-center justify-between rounded-2xl bg-surface px-4 text-left text-sm active:scale-[0.99]">
        <span><span className="font-semibold">{t('Your showcase')}</span> <span className="text-muted">{me.showcase?.length ? t('{n} stats', { n: me.showcase.length }) : ''}</span></span>
        <span aria-hidden="true" className="text-muted">›</span>
      </button>
      {showcase && <ShowcaseSheet onClose={() => setShowcase(false)} onSaved={() => { setShowcase(false); void refresh() }} />}
      {socials && <SocialsSheet current={mine.socials ?? {}} onClose={() => setSocials(false)} onSaved={() => { setSocials(false); void refresh() }} />}

      {newFriend !== null && (
        <section className="rise mt-6 flex items-center gap-3 rounded-[24px] border border-red/50 bg-surface p-4" aria-live="polite">
          <p className="m-0 min-w-0 flex-1 font-semibold">{t('You and {name} are friends now.', { name: newFriend || t('your friend') })}</p>
          <button onClick={() => setNewFriend(null)} className="min-h-10 shrink-0 px-2 text-sm font-semibold text-muted">{t('OK')}</button>
        </section>
      )}

      {incoming.length > 0 && (
        <section className="rise mt-6 rounded-[24px] border border-red/50 bg-surface p-4" aria-label={t('Friend requests')}>
          <h2 className="m-0 mb-3 font-display text-base uppercase">{t('Friend requests')}</h2>
          <ul className="m-0 flex list-none flex-col gap-2 p-0">
            {incoming.map((r) => (
              <li key={r.user_id} className="flex items-center gap-3">
                <Avatar url={r.avatar_path ? urls[r.avatar_path] : undefined} name={r.display_name || r.username} />
                <span className="min-w-0 flex-1 truncate"><strong>{r.display_name || r.username}</strong> <span className="text-muted">@{r.username} #{r.number}</span></span>
                <button onClick={async () => { await removeFriend(r.user_id); void refresh() }} className="min-h-10 px-2 text-sm font-semibold text-muted">{t('Decline')}</button>
                <Button size="sm" onClick={async () => { await acceptFriend(r.user_id); void refresh() }}>{t('Accept')}</Button>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section className="mt-6 rounded-[24px] bg-surface p-4" aria-label={t('Leaderboard')}>
        <h2 className="m-0 mb-3 font-display text-base uppercase">{t('Leaderboard')}</h2>
        <ol className="m-0 flex list-none flex-col gap-2 p-0">
          {board.map((p, i) => {
            const you = p.user_id === mine.user_id
            const a = activity(p.last_active)
            return (
              <li key={p.user_id}>
                <Row rank={i + 1} name={you ? t('{name} (you)', { name: p.display_name || p.username }) : p.display_name || p.username} number={p.number}
                  sub={you ? t('You') : a.label} online={!you && a.online} avatar={p.avatar_path ? urls[p.avatar_path] : undefined}
                  streak={you ? streak.days : p.streak} lit={you ? streak.today : p.trained_today} rating={p.rating}
                  onOpen={() => setOpen(p)} highlight={you} />
              </li>
            )
          })}
        </ol>
        {board.length <= 1 && <p className="m-0 mt-3 text-sm text-muted">{t('Add friends below: they show up here, ranked by streak, then rating.')}</p>}
      </section>

      {onInvite && (
        <button onClick={onInvite} className="mt-4 flex min-h-14 w-full items-center gap-3 rounded-[24px] bg-red px-4 py-3 text-left text-on-red transition-transform duration-150 ease-snap active:scale-[0.98]">
          <QrGlyph />
          <span className="min-w-0 flex-1">
            <span className="block font-display text-sm uppercase">{t('Show my QR')}</span>
            <span className="block text-sm opacity-85">{t('A friend scans it and you’re friends straight away.')}</span>
          </span>
        </button>
      )}

      <AddFriend onChanged={refresh} />

      {outgoing.length > 0 && (
        <section className="mt-4" aria-label={t('Sent requests')}>
          <h3 className="m-0 mb-2 font-display text-sm uppercase text-muted">{t('Waiting for them to accept')}</h3>
          <ul className="m-0 flex list-none flex-col gap-2 p-0">
            {outgoing.map((r) => (
              <li key={r.user_id} className="flex items-center gap-3 rounded-2xl bg-surface px-3 py-2">
                <Avatar url={r.avatar_path ? urls[r.avatar_path] : undefined} name={r.display_name || r.username} />
                <span className="min-w-0 flex-1 truncate">@{r.username} <span className="text-muted">#{r.number}</span></span>
                <button onClick={async () => { await removeFriend(r.user_id); void refresh() }} className="min-h-10 px-2 text-sm font-semibold text-muted">{t('Cancel')}</button>
              </li>
            ))}
          </ul>
        </section>
      )}

      {open && <FriendSheet p={open} photo={open.avatar_path ? urls[open.avatar_path] : undefined} you={open.user_id === mine.user_id}
        onClose={() => setOpen(null)} onRemove={async () => { if (!confirm(t('Remove {name} from your friends?', { name: open.display_name || open.username }))) return; await removeFriend(open.user_id); setOpen(null); void refresh() }} />}
    </Shell>
  )
}

function Row({ rank, name, number, sub, streak, lit, rating, avatar, online, onOpen, highlight }: {
  rank: number; name: string; number: number; sub: string; streak: number; lit: boolean; rating: number | null
  avatar?: string; online?: boolean; onOpen?: () => void; highlight?: boolean
}) {
  const body = (
    <>
      <span className="w-5 shrink-0 text-center font-display text-lg text-muted">{rank}</span>
      <span className="relative shrink-0">
        <Avatar url={avatar} name={name} />
        {online && <span className="absolute -right-0.5 -bottom-0.5 h-3.5 w-3.5 rounded-full border-2 border-surface-2 bg-[#2fbf71]" aria-label={t('Online')} />}
      </span>
      <span className="min-w-0 flex-1 text-left">
        <span className="block truncate font-semibold">{name} <span className="text-muted">#{number}</span></span>
        <span className={`text-xs ${online ? 'text-[#2fbf71]' : 'text-muted'}`}>{sub}</span>
      </span>
      <span className="flex items-center gap-1 font-display tabular-nums" aria-label={`Streak ${streak}`}>
        <FlameIcon lit={streak > 0} className={`h-5 w-5 ${lit ? 'drop-shadow-[0_0_5px_rgba(255,90,31,.7)]' : ''}`} />{streak}
      </span>
      <span className="w-9 shrink-0 text-right font-display text-lg tabular-nums" aria-label={`Rating ${rating ?? 'none'}`}>{rating ?? '–'}</span>
    </>
  )
  const cls = `flex w-full items-center gap-3 rounded-2xl px-3 py-2.5 ${highlight ? 'bg-surface-2 ring-1 ring-red/40' : 'bg-surface-2'}`
  return onOpen ? <button onClick={onOpen} className={`${cls} active:scale-[0.99]`}>{body}</button> : <div className={cls}>{body}</div>
}

// First open, nothing kept yet: the page's shape in grey (your row, the leaderboard), not a line of text.
function TeamSkeleton() {
  const bar = 'rounded-full bg-surface-2 animate-pulse motion-reduce:animate-none'
  return (
    <div aria-busy="true" aria-label={t('Loading your team…')}>
      <div className="mt-4 flex items-center gap-3">
        <span className="h-16 w-16 shrink-0 rounded-full bg-surface animate-pulse motion-reduce:animate-none" />
        <span className="flex flex-1 flex-col gap-2"><span className={`h-4 w-32 ${bar}`} /><span className={`h-3 w-48 ${bar}`} /></span>
      </div>
      <div className="mt-6 rounded-[24px] bg-surface p-4">
        <span className={`block h-4 w-28 ${bar}`} />
        {[0, 1].map((i) => <span key={i} className="mt-3 block h-[60px] rounded-2xl bg-surface-2 animate-pulse motion-reduce:animate-none" />)}
      </div>
    </div>
  )
}

// The initial sits underneath; the photo fades in over it once loaded (no pop, no blank circle).
export function Avatar({ url, name, big = false }: { url?: string; name: string; big?: boolean }) {
  const size = big ? 'h-16 w-16 text-xl' : 'h-10 w-10 text-sm'
  const [loaded, setLoaded] = useState(false)
  return (
    <span className={`${size} relative grid shrink-0 place-items-center overflow-hidden rounded-full bg-surface font-display uppercase text-muted`}>
      <span aria-hidden="true">{name.slice(0, 1)}</span>
      {url && <img src={url} alt="" onLoad={() => setLoaded(true)} ref={(el) => { if (el?.complete && el.naturalWidth) setLoaded(true) }}
        className={`absolute inset-0 h-full w-full object-cover transition-opacity duration-200 ${loaded ? 'opacity-100' : 'opacity-0'}`} />}
    </span>
  )
}

function AvatarPicker({ url, name, onChanged }: { url?: string; name: string; onChanged: () => void }) {
  const [busy, setBusy] = useState(false)
  const [cropping, setCropping] = useState<Blob | null>(null)
  const upload = async (f: Blob) => {
    setBusy(true)
    const ok = await setAvatar(f)
    setBusy(false)
    if (ok) onChanged(); else alert(t("Couldn't upload the photo. Check your connection and try again."))
  }
  return (<>
    {cropping && <CropSheet file={cropping} title={t('Profile picture')} size={512} onCancel={() => setCropping(null)} onDone={(b) => { setCropping(null); void upload(b) }} />}
    <label className="relative shrink-0 cursor-pointer" aria-label={t('Change your profile picture')}>
      <Avatar url={url} name={name} big />
      <span className="absolute -right-1 -bottom-1 grid h-6 w-6 place-items-center rounded-full bg-red text-xs text-on-red">{busy ? '…' : '+'}</span>
      <input type="file" accept="image/*" className="sr-only" onChange={async (e) => {
        const f = e.target.files?.[0]
        e.target.value = ''
        if (f) setCropping(f)
      }} />
    </label>
  </>)
}

export function UsernameForm({ current, profile, onDone, onCancel }: { current?: string; profile: Profile; onDone: () => void; onCancel?: () => void }) {
  const [name, setName] = useState(current ?? '')
  const [msg, setMsg] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const valid = USERNAME.test(cleanUsername(name))
  return (
    <form className="mt-4 rounded-[24px] bg-surface p-4" onSubmit={async (e) => {
      e.preventDefault()
      if (!valid) return
      setBusy(true)
      const r = await claimUsername(name, profile)
      setBusy(false)
      if (r === 'ok') onDone()
      else setMsg(r === 'taken' ? t('That username is taken.') : r === 'too-soon' ? t('You can change your username once every 30 days.') : r === 'invalid' ? t('3–20 letters, numbers, dots or underscores.') : t("Couldn't save. Check your connection."))
    }}>
      <h2 className="m-0 font-display text-base uppercase">{current ? t('Change your username') : t('Pick your username')}</h2>
      <p className="m-0 mt-1 text-sm text-muted">{t('Friends find you with your username and shirt number (#{n}).', { n: profile.number })}{current ? '' : ' ' + t('You can change it later.')}</p>
      <label htmlFor="team-username" className="mt-4 block text-sm text-muted">{t('Username')}</label>
      <div className="mt-1 flex items-center rounded-2xl bg-surface-2 px-3">
        <span className="text-muted">@</span>
        <input id="team-username" value={name} onChange={(e) => { setName(e.target.value); setMsg(null) }} autoCapitalize="none" autoCorrect="off" spellCheck={false}
          placeholder={t('e.g. peter.7')} className="min-h-12 min-w-0 flex-1 bg-transparent px-1 text-[16px] text-ink placeholder:text-muted" />
      </div>
      <p className={`m-0 mt-1 text-sm ${msg ? 'text-red-ink' : 'text-muted'}`}>{msg ?? t('3–20 letters, numbers, dots or underscores.')}</p>
      <div className="mt-4 flex gap-2">
        {onCancel && <Button type="button" variant="ghost" className="flex-1 bg-surface-2" onClick={onCancel}>{t('Cancel')}</Button>}
        <Button type="submit" className="flex-1" disabled={!valid || busy}>{busy ? 'Saving…' : t('Save')}</Button>
      </div>
    </form>
  )
}

function AddFriend({ onChanged }: { onChanged: () => void }) {
  const [name, setName] = useState('')
  const [num, setNum] = useState('')
  const [found, setFound] = useState<FoundPlayer | null | undefined>(undefined) // undefined: not searched
  const [url, setUrl] = useState<string | undefined>()
  const [busy, setBusy] = useState(false)
  const search = async () => {
    setBusy(true)
    try {
      const f = await findPlayer(name, Number(num))
      setFound(f)
      setUrl(f?.avatar_path ? (await avatarUrls([f.avatar_path]))[f.avatar_path] : undefined)
    } catch { setFound(null) }
    setBusy(false)
  }
  const field = 'min-h-12 min-w-0 rounded-2xl bg-surface-2 px-3 text-[16px] text-ink placeholder:text-muted'
  return (
    <section className="mt-4 rounded-[24px] bg-surface p-4" aria-label={t('Add a friend')}>
      <h2 className="m-0 font-display text-base uppercase">{t('Add a friend')}</h2>
      <p className="m-0 mt-1 text-sm text-muted">{t('Their username and shirt number, both exact.')}</p>
      <form className="mt-3 flex gap-2" onSubmit={(e) => { e.preventDefault(); if (name && num) void search() }}>
        <input aria-label={t("Friend's username")} value={name} onChange={(e) => { setName(e.target.value); setFound(undefined) }} placeholder={t('@username')}
          autoCapitalize="none" autoCorrect="off" spellCheck={false} className={`${field} flex-1`} />
        <input aria-label={t("Friend's shirt number")} value={num} onChange={(e) => { setNum(e.target.value.replace(/\D/g, '').slice(0, 2)); setFound(undefined) }}
          placeholder="#" inputMode="numeric" className={`${field} w-16 text-center`} />
        <Button type="submit" size="sm" disabled={!name || !num || busy}>{t('Find')}</Button>
      </form>
      {found === null && <p className="m-0 mt-3 text-sm text-muted">{t('No player with that username and number.')}</p>}
      {found && (
        <div className="rise mt-3 flex items-center gap-3 rounded-2xl bg-surface-2 p-3">
          <Avatar url={url} name={found.display_name || found.username} big />
          <span className="min-w-0 flex-1">
            <strong className="block truncate">{found.display_name || found.username}</strong>
            <span className="text-sm text-muted">@{found.username} · #{found.number}</span>
          </span>
          {found.friendship === 'friends' ? <span className="text-sm text-muted">{t('Friends ✓')}</span>
            : found.friendship === 'requested' ? <span className="text-sm text-muted">{t('Requested')}</span>
              : found.friendship === 'asked-you'
                ? <Button size="sm" onClick={async () => { await acceptFriend(found.user_id); setFound({ ...found, friendship: 'friends' }); onChanged() }}>{t('Accept')}</Button>
                : <Button size="sm" onClick={async () => { if (await askFriend(found.user_id)) { setFound({ ...found, friendship: 'requested' }); onChanged() } }}>{t('Add')}</Button>}
        </div>
      )}
    </section>
  )
}

// A friend's (or teammate's) player card, from what they published. Tap the card to turn it over: "See full profile" shows
// their week and latest matches; a teammate's also shows the rating test results, the training log and body (lib/teams).
export function FriendSheet({ p, photo, you, friend = true, onClose, onRemove }: { p: TeamProfile; photo?: string; you: boolean; friend?: boolean; onClose: () => void; onRemove?: () => void }) {
  const profile: Profile = {
    name: p.display_name || p.username, number: p.number, positions: p.positions as Position[],
    foot: p.foot as Foot, accent: p.accent as Accent, idol: '',
  }
  const [over, setOver] = useState(false)
  const [full, setFull] = useState(false)
  const reduce = useReducedMotion()
  const hide = { backfaceVisibility: 'hidden', WebkitBackfaceVisibility: 'hidden' } as const
  if (full) return (
    <Sheet label={t("{name}'s profile", { name: profile.name })} onClose={onClose}>
      <FriendProfile p={p} name={profile.name} onBack={() => { setFull(false); setOver(false) }} />
    </Sheet>
  )
  return (
    <Sheet label={`${profile.name}'s card`} onClose={onClose}>
        <div className="mx-auto w-full max-w-[260px] [perspective:1400px]">
          <motion.div className="relative w-full [transform-style:preserve-3d]" initial={false} animate={{ rotateY: over ? 180 : 0 }}
            transition={reduce ? { duration: 0 } : { type: 'spring', stiffness: 140, damping: 18, mass: 0.9 }}>
            <button type="button" onClick={() => setOver(true)} aria-hidden={over} aria-label={t("Turn {name}'s card over", { name: profile.name })}
              className="block w-full touch-manipulation select-none [-webkit-tap-highlight-color:transparent]" style={hide}>
              <PlayerCard p={profile} stats={p.card} photo={photo} />
            </button>
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 rounded-[28px] bg-surface-2 p-5 text-center" style={{ ...hide, transform: 'rotateY(180deg)' }} aria-hidden={!over}>
              <p className="m-0 font-display text-xl uppercase leading-tight">{profile.name}</p>
              <p className="m-0 text-sm text-muted">@{p.username} · #{p.number}</p>
              <Button block onClick={() => setFull(true)}>{t('See full profile')}</Button>
              <button type="button" onClick={() => setOver(false)} className="min-h-10 text-sm font-semibold text-muted">{t('Back to the card')}</button>
            </div>
          </motion.div>
        </div>
        {!over && <p className="m-0 mt-2 text-center text-xs text-muted">{t('Tap the card for the full profile.')}</p>}
        <div className="mt-4 grid grid-cols-2 gap-2 text-center">
          <Stat label={t('Streak')} value={`${p.streak}`} />
          <Stat label={t('Best')} value={`${p.best_streak}`} />
        </div>
        {!!p.showcase?.length && (
          <ul className="m-0 mt-3 grid list-none grid-cols-3 gap-2 p-0 text-center" aria-label={t('Showcase')}>
            {p.showcase.slice(0, 6).map((x) => (
              <li key={x.k} className="rounded-2xl bg-surface-2 px-2 py-2.5">
                <span className="block font-display text-base tabular-nums leading-tight">{x.v}</span>
                <span className="block text-[11px] leading-tight text-muted">{showcaseLabel(x.k)}</span>
              </li>
            ))}
          </ul>
        )}
        {!p.card && <p className="m-0 mt-3 text-center text-sm text-muted">{t('Not rated yet.')}</p>}
        {!you && <SocialButtons socials={p.socials} />}
        <div className="mt-5 flex gap-3">
          {!you && friend && onRemove && <Button variant="ghost" className="flex-1 bg-surface-2" onClick={onRemove}>{t('Remove friend')}</Button>}
          <Button className="flex-1" onClick={onClose}>{t('Close')}</Button>
        </div>
    </Sheet>
  )
}

const shortDay = (iso: string) => { const [y, m, d] = iso.split('-').map(Number); return new Date(y, m - 1, d).toLocaleDateString(locale(), { weekday: 'short', day: 'numeric', month: 'short' }) }

// A friend's full profile: this week (the same chart as yours) and their latest matches.
function FriendProfile({ p, name, onBack }: { p: TeamProfile; name: string; onBack: () => void }) {
  const week = weekEntries(p.recent)
  const matches = p.recent?.matches ?? []
  // teammates only (row-level security returns nothing otherwise); undefined while it loads
  const [card, setCard] = useState<Partial<TeamCard> | null | undefined>(undefined)
  useEffect(() => { let on = true; void teamCard(p.user_id).then((c) => { if (on) setCard(c) }); return () => { on = false } }, [p.user_id])
  return (
    <>
      <div className="flex items-center gap-2">
        <button onClick={onBack} aria-label={t('Back')} className="grid h-9 w-9 place-items-center rounded-full bg-surface-2 text-lg active:scale-95">‹</button>
        <h2 className="m-0 min-w-0 flex-1 truncate font-display text-xl uppercase">{name}</h2>
      </div>
      {card === undefined ? (
        // one wait for the whole profile (the teammates part included), not the week first and the rest popping in
        <div aria-busy="true" aria-label={t('Loading…')} className="mt-4 flex flex-col gap-3">
          {[0, 1, 2].map((i) => <span key={i} className="block h-24 rounded-2xl bg-surface-2 animate-pulse motion-reduce:animate-none" />)}
        </div>
      ) : <>
      <SectionHead title={t('This week')} />
      {week.length ? <WeekChart history={week} /> : <p className="m-0 rounded-2xl bg-surface-2 p-4 text-sm text-muted">{t('No sessions this week yet.')}</p>}
      <SectionHead title={t('Matches')} />
      {matches.length ? (
        <ul className="m-0 flex list-none flex-col gap-2 p-0">
          {matches.map((m) => {
            const r = Math.sign(m.us - m.them)
            return (
              <li key={m.d} className="flex items-center gap-3 rounded-[16px] bg-surface-2 py-3 pr-3 pl-4">
                <span className={`grid h-8 w-8 shrink-0 place-items-center rounded-full font-display text-sm ${r > 0 ? 'bg-[#12a150] text-white' : r < 0 ? 'bg-[#e2452b] text-white' : 'bg-surface'}`}>
                  {r > 0 ? t('W|win') : r < 0 ? t('L|loss') : t('D|draw')}
                </span>
                <span className="min-w-0 flex-1">
                  <span className="block font-semibold tabular-nums">{m.us}–{m.them}</span>
                  <span className="text-sm text-muted">{shortDay(m.d)}{m.g || m.a ? ` · ${t('{g} G, {a} A', { g: m.g, a: m.a })}` : ''}</span>
                </span>
                <span className="font-display text-lg tabular-nums">{m.r.toFixed(1)}</span>
              </li>
            )
          })}
        </ul>
      ) : <p className="m-0 rounded-2xl bg-surface-2 p-4 text-sm text-muted">{t('No matches reviewed yet.')}</p>}
      {card ? <TeammateExtras card={card} /> : <p className="m-0 mt-4 text-center text-xs text-muted">{t('Teammates see more: rating test results, the full log and body.')}</p>}
      </>}
    </>
  )
}

// What only teammates see: the rating tests' raw results, body, and the training log (newest first).
function TeammateExtras({ card }: { card: Partial<TeamCard> }) {
  const [all, setAll] = useState(false)
  const tests = card.tests ?? [], log = card.log ?? [], body = card.body
  const shown = all ? log : log.slice(0, 8)
  return (
    <>
      {tests.length > 0 && <>
        <SectionHead title={t('Rating tests')} />
        <ul className="m-0 grid list-none grid-cols-2 gap-2 p-0">
          {tests.map((x) => (
            <li key={x.s} className="rounded-2xl bg-surface-2 px-3 py-2.5">
              <span className="block font-display text-base tabular-nums leading-tight">{resultText(x.s, x.v)}</span>
              <span className="block text-[11px] leading-tight text-muted">{TESTS.find((y) => y.stat === x.s)?.name ?? x.s}</span>
            </li>
          ))}
        </ul>
      </>}
      {body && <>
        <SectionHead title={t('Body')} />
        <div className="grid grid-cols-3 gap-2 text-center">
          {body.kg ? <Stat label={t('Weight')} value={`${body.kg} kg`} /> : null}
          {body.fat ? <Stat label={t('Body fat')} value={`${body.fat}%`} /> : null}
          {body.cm ? <Stat label={t('Height')} value={`${body.cm} cm`} /> : null}
        </div>
      </>}
      <SectionHead title={t('Training log')} />
      {log.length ? (
        <ul className="m-0 flex list-none flex-col gap-1.5 p-0">
          {shown.map((s, i) => (
            <li key={i} className="flex items-center gap-3 rounded-[14px] bg-surface-2 px-3 py-2">
              <KindIcon kind={s.k as CardKind} className="h-5 w-5 shrink-0 text-muted" />
              <span className="min-w-0 flex-1">
                <span className="block truncate text-sm font-semibold">{t(s.t)}</span>
                <span className="text-xs text-muted">{shortDay(s.d)}{s.e ? ` · ${t('effort {n}', { n: s.e })}` : ''}</span>
              </span>
              <span className="shrink-0 text-sm tabular-nums text-muted">{t('{n} min', { n: s.m })}</span>
            </li>
          ))}
        </ul>
      ) : <p className="m-0 rounded-2xl bg-surface-2 p-4 text-sm text-muted">{t('No sessions logged yet.')}</p>}
      {log.length > 8 && <button onClick={() => setAll(!all)} className="mt-1 min-h-10 w-full text-sm font-semibold text-red-ink">{all ? t('Show less') : t('Full log · {n} sessions', { n: log.length })}</button>}
    </>
  )
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-2xl bg-surface-2 px-2 py-3">
      <span className="block font-display text-lg tabular-nums leading-tight">{value}</span>
      <span className="text-xs text-muted">{label}</span>
    </div>
  )
}

const QrGlyph = () => (
  <svg viewBox="0 0 24 24" className="h-7 w-7 shrink-0" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <rect x="3" y="3" width="7" height="7" rx="1" /><rect x="14" y="3" width="7" height="7" rx="1" /><rect x="3" y="14" width="7" height="7" rx="1" />
    <path d="M14 14h3v3h-3zM20 14v.01M14 20h.01M17 20h4v-3" />
  </svg>
)
