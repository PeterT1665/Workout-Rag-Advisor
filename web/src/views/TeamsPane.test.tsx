import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'

// The Teams screen against a stand-in server (the real rules: supabase/tests/teams_test.sql).
const ME = 'me-id'
const TEAM = { id: 't1', name: 'Sunday FC', code: 'ABC234', created_by: ME, role: 'coach' as const }
const prof = (id: string, name: string, n: number) => ({ user_id: id, username: name.toLowerCase(), display_name: name, number: n, positions: [], foot: 'right', accent: 'red', avatar_path: null, card: null, rating: null, streak: 0, best_streak: 0, trained_today: false, last_active: null })
vi.mock('../lib/teams', async (orig) => ({
  ...(await orig<object>()),
  myTeams: async () => [TEAM],
  feed: async () => [{ id: 'p1', team_id: 't1', user_id: 'sam', created_at: new Date().toISOString(), day: '2026-12-03', kind: 'gym', title: 'Upper', minutes: 52, photo_path: null,
    body: { stats: [{ k: 'effort', v: '7.4' }, { k: 'load', v: '385' }], log: [{ n: 'Bench press', d: '60×8 · 65×6', s: 2, e: 8, i: 0.82, b: true }] }, author: { username: 'sam', display_name: 'Sam', number: 11, avatar_path: null } }],
  members: async () => [{ user_id: ME, role: 'coach', profile: prof(ME, 'Peter', 7) }, { user_id: 'sam', role: 'player', profile: prof('sam', 'Sam', 11) }],
  postPhotoUrls: async () => ({}),
  setRole: vi.fn(async () => true),
  removeMember: vi.fn(async () => true),
  newCode: vi.fn(async () => 'XYZ789'),
}))
vi.mock('../lib/team', async (orig) => ({ ...(await orig<object>()), avatarUrls: async () => ({}) }))

const { TeamsPane } = await import('./TeamsPane')
afterEach(cleanup)

test('a team opens to its feed: tap the photo for the numbers, Full workout for every set', async () => {
  render(<TeamsPane myId={ME} />)
  fireEvent.click(await screen.findByRole('button', { name: /Sunday FC/ }))
  fireEvent.click(await screen.findByRole('button', { name: /Upper: tap for the log/ }))
  expect(await screen.findByText('7.4')).toBeTruthy()
  expect(screen.getByText('65×6')).toBeTruthy() // the top set on the back
  fireEvent.click(screen.getByRole('button', { name: 'Full workout' }))
  expect(await screen.findByText('60×8 · 65×6')).toBeTruthy()
  expect(screen.getByText('Very hard')).toBeTruthy()
  expect(screen.getByText('ABC234')).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'Delete' })).toBeNull() // someone else's post
})

test('members: coaches first; the creator can make a player a coach', async () => {
  const { setRole } = await import('../lib/teams')
  render(<TeamsPane myId={ME} />)
  fireEvent.click(await screen.findByRole('button', { name: /Sunday FC/ }))
  fireEvent.click(await screen.findByRole('tab', { name: /Members/ }))
  const names = screen.getAllByText(/Peter|Sam/).map((x) => x.textContent)
  expect(names[0]).toMatch(/Peter/)
  fireEvent.click(screen.getByRole('button', { name: 'Make coach' }))
  expect(setRole).toHaveBeenCalledWith('t1', 'sam', 'coach')
})

test('a coach removes a player (not themselves) and gets a new code', async () => {
  const { removeMember } = await import('../lib/teams')
  vi.spyOn(window, 'confirm').mockReturnValue(true)
  render(<TeamsPane myId={ME} />)
  fireEvent.click(await screen.findByRole('button', { name: /Sunday FC/ }))
  fireEvent.click(await screen.findByRole('button', { name: 'New code' }))
  expect(await screen.findByText('XYZ789')).toBeTruthy()
  fireEvent.click(screen.getByRole('tab', { name: /Members/ }))
  expect(screen.queryByRole('button', { name: /Remove Peter/ })).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Remove Sam from the team' }))
  expect(removeMember).toHaveBeenCalledWith('t1', 'sam')
})
