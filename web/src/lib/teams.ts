// Teams (Batch C, field note 87). Server rules: supabase/migrations/0017_teams.sql. A team has a name and a 6-letter code;
// anyone with the code joins. Coaches and players both post; nobody removes another player's post. Teammates see each
// other's profile like friends, plus a teammates-only card (the 6 test results, the training log, body).
import { supabase } from './supabase'
import { currentUser } from './sync'
import { TESTS, type Stat } from './testday'
import { load, loadHistory, save, type HistoryEntry } from './storage'
import { bestsFrom, scoreLifts, type LiftLog, type LiftScore } from './lifts'
import type { Profile } from './profile'
import type { TeamProfile } from './team'

export type Role = 'coach' | 'player'
export type Team = { id: string; name: string; code: string; created_by: string | null; role: Role }
export type Member = { user_id: string; role: Role; profile: TeamProfile | null }
export type PostStat = { k: 'effort' | 'load' | 'target' | 'corners' | 'dribbles' | 'passes' | 'juggles'; v: string }
// exercise (library name) and its sets, e.g. "60×8 · 60×8 · 65×6"; scored on the poster's phone against their own bests:
// s sets, e effort for that exercise (1–10), i share of their max (0–1), b a new best
export type PostLine = { n: string; d: string; s?: number; e?: number; i?: number; b?: true }
export type PostBody = { stats: PostStat[]; log: PostLine[] }
export type Post = {
  id: string; team_id: string; user_id: string; created_at: string; day: string
  kind: 'football' | 'gym' | 'home' | 'recovery' | 'match'; title: string; minutes: number
  body: Partial<PostBody>; photo_path: string | null
  author: Pick<TeamProfile, 'username' | 'display_name' | 'number' | 'avatar_path'> | null
}
// What teammates see beyond the profile row.
export type TeamCard = {
  tests: { s: Stat; v: number }[] // raw results of the rating tests
  log: { d: string; k: string; t: string; m: number; e?: number; l?: number }[] // newest first
  body?: { kg?: number; fat?: number; cm?: number }
}

export const CODE = /^[A-HJ-NP-Z2-9]{6}$/
export const cleanCode = (s: string) => s.toUpperCase().replace(/[^A-Z0-9]/g, '')

async function me() {
  const u = await currentUser()
  if (!u) throw new Error('signed-out')
  return u.id
}

// ---------- pure: what goes in a post and on the teammates card ----------
const sets = (l: LiftLog) => l.sets.filter((s) => s.reps).map((s) => (s.kg ? `${s.kg}×${s.reps}` : `${s.reps}`)).join(' · ')
export const kindOf = (type?: string): Post['kind'] => (type === 'gym' || type === 'home' || type === 'recovery' ? type : 'football')

export function postBodyOf(h: HistoryEntry, scores: LiftScore[] = []): PostBody {
  const stats: PostStat[] = []
  if (h.effort || h.rpe) stats.push({ k: 'effort', v: h.effort ? h.effort.toFixed(1) : String(h.rpe) })
  if (h.load) stats.push({ k: 'load', v: String(h.load) })
  const tl = h.tally
  if (tl?.shots) stats.push({ k: 'target', v: `${tl.onTarget ?? 0}/${tl.shots}` })
  if (tl?.corners) stats.push({ k: 'corners', v: String(tl.corners) })
  if (tl?.dribbles) stats.push({ k: 'dribbles', v: String(tl.dribbles) })
  if (tl?.passes) stats.push({ k: 'passes', v: String(tl.passes) })
  if (tl?.juggles) stats.push({ k: 'juggles', v: String(tl.juggles) })
  const log = (h.lifts ?? []).filter((l) => l.sets.some((s) => s.reps)).slice(0, 12).map((l): PostLine => {
    const sc = scores.find((x) => x.name === l.name)
    return { n: l.name.slice(0, 60), d: sets(l).slice(0, 80), ...(sc ? { s: sc.sets, e: Math.round(sc.effort * 10) / 10, i: Math.round(sc.intensity * 100) / 100, ...(sc.best ? { b: true as const } : {}) } : {}) }
  })
  return { stats: stats.slice(0, 6), log }
}

export function teamCardOf(p: Pick<Profile, 'ratings' | 'body' | 'heightCm' | 'teamBody'>, history: HistoryEntry[]): TeamCard {
  const tests = TESTS.flatMap((x) => { const v = p.ratings?.raw[x.stat]; return v ? [{ s: x.stat, v }] : [] })
  const log = history.filter((h) => !h.deleted).slice(-60).reverse()
    .map((h) => ({ d: h.date, k: kindOf(h.type), t: h.title.slice(0, 40), m: Math.round(h.minutes), ...(h.effort ? { e: Math.round(h.effort * 10) / 10 } : {}), ...(h.load ? { l: h.load } : {}) }))
  const last = p.body?.[p.body.length - 1]
  const fat = [...(p.body ?? [])].reverse().find((b) => b.fat)?.fat
  const body = p.teamBody === false ? undefined : { ...(last ? { kg: last.kg } : {}), ...(fat ? { fat } : {}), ...(p.heightCm ? { cm: p.heightCm } : {}) }
  return { tests, log, ...(body && Object.keys(body).length ? { body } : {}) }
}

// ---------- server ----------
export async function myTeams(): Promise<Team[]> {
  const sb = await supabase()
  const id = await me()
  const { data, error } = await sb.from('team_members').select('role, teams(id, name, code, created_by)').eq('user_id', id)
  if (error) throw error
  type Row = { role: Role; teams: Omit<Team, 'role'> | null }
  return ((data as unknown as Row[] | null) ?? []).filter((r) => r.teams).map((r) => ({ ...r.teams!, role: r.role }))
    .sort((a, b) => a.name.localeCompare(b.name))
}

export type CreateResult = { ok: true; team: { id: string; name: string; code: string } } | { ok: false; why: 'invalid' | 'too-many' | 'offline' }
export async function createTeam(name: string, coach: boolean): Promise<CreateResult> {
  const n = name.trim()
  if (n.length < 2 || n.length > 40) return { ok: false, why: 'invalid' }
  try {
    const sb = await supabase()
    const { data, error } = await sb.rpc('create_team', { p_name: n, p_coach: coach })
    if (error) return { ok: false, why: error.message.includes('too_many_teams') ? 'too-many' : 'offline' }
    const team = (data as { id: string; name: string; code: string }[] | null)?.[0]
    return team ? { ok: true, team } : { ok: false, why: 'offline' }
  } catch { return { ok: false, why: 'offline' } }
}

export type JoinResult = { ok: true; team: { id: string; name: string } } | { ok: false; why: 'not-found' | 'full' | 'offline' }
export async function joinTeam(code: string): Promise<JoinResult> {
  const c = cleanCode(code)
  if (!CODE.test(c)) return { ok: false, why: 'not-found' }
  try {
    const sb = await supabase()
    const { data, error } = await sb.rpc('join_team', { p_code: c })
    if (error) return { ok: false, why: error.message.includes('team_full') ? 'full' : 'offline' }
    const team = (data as { id: string; name: string }[] | null)?.[0]
    return team ? { ok: true, team } : { ok: false, why: 'not-found' }
  } catch { return { ok: false, why: 'offline' } }
}

export async function leaveTeam(teamId: string): Promise<boolean> {
  try {
    const sb = await supabase()
    const { error } = await sb.from('team_members').delete().eq('team_id', teamId).eq('user_id', await me())
    return !error
  } catch { return false }
}

export async function setRole(teamId: string, userId: string, role: Role): Promise<boolean> {
  try {
    const sb = await supabase()
    const { data } = await sb.rpc('set_team_role', { p_team: teamId, p_user: userId, p_role: role })
    return data === true
  } catch { return false }
}

// Coaches: remove a player (the creator can remove coaches too; nobody removes the creator). Their posts leave the feed.
export async function removeMember(teamId: string, userId: string): Promise<boolean> {
  try {
    const sb = await supabase()
    const { data } = await sb.rpc('remove_team_member', { p_team: teamId, p_user: userId })
    return data === true
  } catch { return false }
}

// Coaches: a new code for the team; the old one stops working at once. Null when it didn't happen.
export async function newCode(teamId: string): Promise<string | null> {
  try {
    const sb = await supabase()
    const { data } = await sb.rpc('new_team_code', { p_team: teamId })
    return typeof data === 'string' && CODE.test(data) ? data : null
  } catch { return null }
}

export async function members(teamId: string): Promise<Member[]> {
  const sb = await supabase()
  const { data, error } = await sb.from('team_members').select('user_id, role, profile:profiles(*)').eq('team_id', teamId)
  if (error) throw error
  return ((data as unknown as Member[] | null) ?? [])
    .sort((a, b) => (a.role === b.role ? 0 : a.role === 'coach' ? -1 : 1) || (a.profile?.display_name || a.profile?.username || '').localeCompare(b.profile?.display_name || b.profile?.username || ''))
}

export async function feed(teamId: string, limit = 30): Promise<Post[]> {
  const sb = await supabase()
  const { data, error } = await sb.from('team_posts')
    .select('id, team_id, user_id, created_at, day, kind, title, minutes, body, photo_path, author:profiles(username, display_name, number, avatar_path)')
    .eq('team_id', teamId).order('created_at', { ascending: false }).limit(limit)
  if (error) throw error
  return (data as unknown as Post[] | null) ?? []
}

// One post per team; the photo is uploaded once (photos/<you>/team/<file>.jpg, readable by teammates only).
export async function postSession(teamIds: string[], h: HistoryEntry, photo?: Blob | null): Promise<boolean> {
  if (!teamIds.length) return true
  try {
    const sb = await supabase()
    const id = await me()
    let photo_path: string | null = null
    if (photo) {
      const path = `${id}/team/${h.date}_${Date.now().toString(36)}.jpg`
      const { error } = await sb.storage.from('photos').upload(path, photo, { contentType: photo.type || 'image/jpeg' })
      if (!error) photo_path = path
    }
    // each exercise scored like the training log does, against the sessions before this one
    const all = loadHistory(), at = all.findIndex((x) => x.id === h.id && x.date === h.date && x.title === h.title)
    const scores = h.rpe && h.lifts?.length ? scoreLifts(h.lifts, h.rpe, bestsFrom(all.slice(0, at < 0 ? all.length : at), h.bw), h.bw).lifts : []
    const row = { user_id: id, day: h.date, kind: kindOf(h.type), title: h.title.slice(0, 60), minutes: Math.max(0, Math.min(600, Math.round(h.minutes))), body: postBodyOf(h, scores), photo_path }
    const { error } = await sb.from('team_posts').insert(teamIds.map((team_id) => ({ ...row, team_id })))
    return !error
  } catch { return false }
}

// The photo goes too, unless the same session was posted to another team that still shows it.
export async function deletePost(postId: string, photoPath?: string | null): Promise<boolean> {
  try {
    const sb = await supabase()
    const { error } = await sb.from('team_posts').delete().eq('id', postId)
    if (!error && photoPath) {
      const { data } = await sb.from('team_posts').select('id').eq('photo_path', photoPath).limit(1)
      if (data && !data.length) await sb.storage.from('photos').remove([photoPath])
    }
    return !error
  } catch { return false }
}

const photoCache = new Map<string, string>()
export async function postPhotoUrls(paths: (string | null)[]): Promise<Record<string, string>> {
  const want = [...new Set(paths.filter((p): p is string => !!p && !photoCache.has(p)))]
  if (want.length) {
    try {
      const sb = await supabase()
      const { data } = await sb.storage.from('photos').createSignedUrls(want, 3600)
      data?.forEach((d, i) => { if (d.signedUrl) photoCache.set(want[i], d.signedUrl) })
    } catch { /* offline: posts show without photos */ }
  }
  return Object.fromEntries(paths.filter((p): p is string => !!p && photoCache.has(p)).map((p) => [p, photoCache.get(p)!]))
}

// Published with the rest of your profile (App), only when you're in a team. False before migration 0017.
export async function publishTeamCard(card: TeamCard): Promise<boolean> {
  try {
    const sb = await supabase()
    const id = await me()
    const { error } = await sb.from('team_cards').upsert({ user_id: id, data: card, updated_at: new Date().toISOString() }, { onConflict: 'user_id' })
    return !error
  } catch { return false }
}

export async function teamCard(userId: string): Promise<Partial<TeamCard> | null> {
  try {
    const sb = await supabase()
    const { data } = await sb.from('team_cards').select('data').eq('user_id', userId).maybeSingle()
    return (data?.data as Partial<TeamCard> | undefined) ?? null
  } catch { return null }
}

// Everyone you share a team with (for "same team" on a friend's card, and the full profile).
export async function teammateIds(): Promise<Set<string>> {
  try {
    const sb = await supabase()
    const id = await me()
    const { data } = await sb.from('team_members').select('user_id')
    return new Set(((data as { user_id: string }[] | null) ?? []).map((r) => r.user_id).filter((u) => u !== id))
  } catch { return new Set() }
}

// Your post photos (for deleting the account).
export async function teamPhotoPaths(userId: string): Promise<string[]> {
  try {
    const sb = await supabase()
    const { data } = await sb.storage.from('photos').list(`${userId}/team`, { limit: 1000 })
    return (data ?? []).map((f) => `${userId}/team/${f.name}`)
  } catch { return [] }
}

// Whether this phone's player is in a team (kept by the Teams screen), so the teammates card is only published then.
export const inTeam = () => load<boolean>('team:in', false)
export const setInTeam = (v: boolean) => save('team:in', v)
// The last list of your teams, so Full time can offer them straight away.
export const cachedTeams = () => load<Team[]>('team:list', [])
export const keepTeams = (list: Team[]) => { save('team:list', list); setInTeam(list.length > 0) }
