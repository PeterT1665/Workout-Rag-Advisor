import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest'
import App from './App'
import { PhoneFrame, showPhoneFrame } from './views/PhoneFrame'
import { getProfile, reloadProfile } from './lib/profile'
import * as push from './lib/push'

vi.mock('./lib/push', async (orig) => ({ ...(await orig<object>()), scheduleRest: vi.fn(async () => {}), cancelRest: vi.fn(async () => {}) }))

const spoken: string[] = []
const played: string[] = []

beforeEach(() => {
  spoken.length = 0
  played.length = 0
  localStorage.clear()
  localStorage.setItem('tour:seen', 'true') // the first-run tour has its own test
  reloadProfile()
  vi.stubGlobal('speechSynthesis', { speak: (u: { text: string }) => spoken.push(u.text), cancel() {}, resume() {} })
  vi.stubGlobal('SpeechSynthesisUtterance', function (this: { text: string }, t: string) { this.text = t })
  vi.stubGlobal('confirm', () => true)
  URL.createObjectURL = (b: Blob) => 'blob:' + ((b as File).name ?? 'x')
  URL.revokeObjectURL = () => {}
  window.HTMLMediaElement.prototype.play = function (this: HTMLMediaElement) {
    played.push(this.src)
    return Promise.resolve()
  }
  window.HTMLMediaElement.prototype.pause = () => {}
})
afterEach(() => { cleanup(); vi.useRealTimers(); vi.unstubAllGlobals() })

const click = (name: RegExp) => fireEvent.click(screen.getByRole('button', { name }))
// the More menu in the Home header: its items are menuitems
const more = (name: string | RegExp) => { fireEvent.click(screen.getAllByRole('button', { name: /^More$/ })[0]); fireEvent.click(screen.getByRole('menuitem', { name })) }
const stepName = () => screen.getByTestId('step-name').textContent ?? ''
const cues = () => spoken.filter((s) => s === 'left' || s === 'right')

describe('app', () => {
  test('session flow: card screen, steps, cues only in 1v1, finish and history', async () => {
    render(<App />)
    click(/All sessions/)
    click(/Close control & 1v1/)
    expect(screen.getByRole('heading', { level: 1 }).textContent).toMatch(/Close control/)
    vi.useFakeTimers({ toFake: ['setTimeout', 'setInterval', 'clearTimeout', 'clearInterval', 'Date'] })
    click(/Start session/)
    expect(screen.getByText(/^off$/i)).toBeTruthy() // kick-off intro first
    act(() => { vi.advanceTimersByTime(1200) })
    expect(screen.queryByRole('blockquote')).toBeNull() // quotes are archived: with nothing to show, the card is skipped
    expect(stepName()).toMatch(/Jog/)
    expect(spoken[0]).toMatch(/Jog/)

    // skip to the 1v1 cue drill
    let guard = 0
    while (!/1v1 reaction/.test(stepName()) && guard++ < 100) click(/^Skip$/)
    expect(cues()).toHaveLength(0)
    act(() => { vi.advanceTimersByTime(38000) })
    expect(cues().length).toBeGreaterThanOrEqual(3)

    // pause freezes the clock
    click(/^Pause$/)
    const frozen = screen.getByText(/left$/).textContent
    act(() => { vi.advanceTimersByTime(5000) })
    expect(screen.getByText(/left$/).textContent).toBe(frozen)
    click(/^Resume$/)

    // skip to the end
    guard = 0
    while (!screen.queryByText(/Session/i, { selector: 'p' }) && guard++ < 200) {
      const skip = screen.queryByRole('button', { name: /^Skip$/ })
      if (!skip) break
      fireEvent.click(skip)
    }
    expect(screen.getByRole('heading', { name: /full\s*time/i })).toBeTruthy()
    // 20-second check-in: effort 7, legs OK, sore hips -> load saved
    fireEvent.click(screen.getByRole('button', { name: 'Effort 7' }))
    fireEvent.click(screen.getByRole('button', { name: 'OK' }))
    fireEvent.click(screen.getByRole('button', { name: 'Hips' }))
    fireEvent.click(screen.getByRole('button', { name: /Save check-in/ }))
    const saved = JSON.parse(localStorage.getItem('history')!).at(-1)
    expect(saved.rpe).toBe(7)
    expect(saved.legs).toBe('ok')
    expect(saved.sore).toEqual(['Hips'])
    expect(saved.load).toBe(saved.minutes * 7)
    expect(screen.getByText(/Session load/)).toBeTruthy()
    expect(spoken.at(-1)).toBe('Session complete. Nice work.')
    const hist = JSON.parse(localStorage.getItem('history')!)
    expect(hist[0].id).toBe('fb-close-control-1v1')
  })

  test('session details: kit check toggles and remembers packed items', () => {
    render(<App />)
    click(/All sessions/)
    click(/Recovery: hips/)
    const boots = screen.getByRole('button', { name: /Water/ })
    expect(boots.getAttribute('aria-pressed')).toBe('false')
    fireEvent.click(boots)
    expect(screen.getByRole('button', { name: /Water/ }).getAttribute('aria-pressed')).toBe('true')
    expect(screen.getByText(/1 of \d packed/)).toBeTruthy()
  })

  test('week: tapping game days rebuilds the plan', () => {
    render(<App />)
    click(/^Week$/)
    expect(screen.getByRole('button', { name: /How your week works/ }).textContent).toMatch(/1 game · 4 football/)
    fireEvent.click(screen.getByRole('button', { name: /Monday: no game/ }))
    expect(screen.getByRole('button', { name: /How your week works/ }).textContent).toMatch(/2 games · 3 football/)
    click(/How your week works/)
    expect(within(screen.getByRole('dialog', { name: 'How your week works' })).getByText('Hard days hard, easy days easy')).toBeTruthy()
    const saved = JSON.parse(localStorage.getItem('games')!)
    expect(saved.map((g: { day: number }) => g.day)).toEqual([0, 2])
  })

  test('week: the gym stepper changes how many gym sessions are planned', () => {
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: /^Week$/ }))
    expect(screen.getByText(/2 gym/)).toBeTruthy() // in season: gym 1 to 2
    click(/More gym sessions/)
    expect(screen.getByText(/3 gym/)).toBeTruthy()
    expect(getProfile().gym).toBe(3)
  })

  test('week: season, football a week and same-day training are the player\'s to set', () => {
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: /^Week$/ }))
    expect(screen.getByRole('button', { name: /How your week works/ }).textContent).toMatch(/4 football/)
    click(/More football sessions/)
    expect(screen.getByRole('button', { name: /How your week works/ }).textContent).toMatch(/5 football/)
    fireEvent.click(screen.getByRole('radio', { name: 'Off season' }))
    expect(getProfile().season).toBe('off'); expect(getProfile().footballPerWeek).toBeUndefined() // a new season starts from its own numbers
    expect(screen.getByRole('button', { name: /How your week works/ }).textContent).toMatch(/3 football · 3 gym/)
    fireEvent.click(screen.getByRole('checkbox', { name: /Football and gym on the same day/ }))
    expect(getProfile().doubleDays).toBe(false)
  })

  test('a rest books the call-back when it starts, again when you leave, and drops it if you stay to the end', () => {
    render(<App />)
    click(/All sessions/)
    click(/Close control & 1v1/)
    vi.useFakeTimers({ toFake: ['setTimeout', 'setInterval', 'clearTimeout', 'clearInterval', 'Date'] })
    click(/Start session/)
    act(() => { vi.advanceTimersByTime(1200) }) // no card screen: the session starts
    let guard = 0
    while (stepName() !== 'Rest' && guard++ < 50) click(/^Skip$/)
    expect(push.scheduleRest).toHaveBeenCalledTimes(1) // booked at the start of the rest
    const [secs, next] = vi.mocked(push.scheduleRest).mock.calls[0]
    expect(secs).toBeGreaterThan(5)
    expect(typeof next).toBe('string')
    const hide = (state: string) => { Object.defineProperty(document, 'visibilityState', { value: state, configurable: true }); act(() => { document.dispatchEvent(new Event('visibilitychange')) }) }
    hide('hidden')
    expect(push.scheduleRest).toHaveBeenCalledTimes(2) // re-booked with the exact time left
    hide('visible')
    expect(push.cancelRest).not.toHaveBeenCalled()
    act(() => { vi.advanceTimersByTime(secs * 1000 - 2000) }) // still here near the end: no notification needed
    expect(push.cancelRest).toHaveBeenCalledTimes(1)
  })

  test('player: the cue fills the screen', () => {
    render(<App />)
    click(/All sessions/)
    click(/Close control & 1v1/)
    vi.useFakeTimers({ toFake: ['setTimeout', 'setInterval', 'clearTimeout', 'clearInterval', 'Date'] })
    click(/Start session/)
    act(() => { vi.advanceTimersByTime(1200) })
    let guard = 0
    while (!/1v1 reaction/.test(stepName()) && guard++ < 200) click(/^Skip$/)
    act(() => { vi.advanceTimersByTime(3200) })
    const cue = screen.getByTestId('cue')
    expect(cue.className).toMatch(/fixed inset-0/)
    expect(cue.className).toMatch(/opacity-100/)
    expect(cue.textContent).toMatch(/Defender commits (left|right)/)
  })

  test('clips opened from home: Done goes back home, not to settings', () => {
    render(<App />)
    more(/^Make it yours$/)
    expect(screen.getByRole('heading', { name: /^Make it yours$/i })).toBeTruthy()
    click(/^Green$/)
    expect(document.documentElement.dataset.accent).toBe('green')
    fireEvent.change(screen.getByLabelText('Role model'), { target: { value: 'Kaka' } })
    expect(getProfile().idol).toBe('Kaka')
    click(/^Done$/)
    expect(screen.queryByRole('heading', { name: /^Settings$/i })).toBeNull()
    expect(screen.getAllByRole('button', { name: /Kick off/ }).length).toBeGreaterThan(0)
  })

  test('builder: customise a recommended session, add dribbling, save as my own', () => {
    render(<App />)
    click(/All sessions/)
    click(/Wall passing, weak foot & shooting/)
    click(/^Customise$/)
    expect((screen.getByLabelText(/Session name/) as HTMLInputElement).value).toMatch(/\(mine\)/)
    click(/Add exercises/)
    fireEvent.click(screen.getByRole('button', { name: /^Dribbling$/ }))
    click(/^Add Toe taps$/)
    click(/Remove Toe taps/) // added by mistake: take it back
    expect(screen.queryByRole('button', { name: /Remove Toe taps/ })).toBeNull()
    click(/^Cone weave dribble$/) // tap the name: details sheet
    const sheet = screen.getByRole('dialog', { name: /Cone weave dribble/ })
    expect(sheet.textContent).toMatch(/Weave through/)
    fireEvent.click(within(sheet).getByRole('button', { name: /Add Cone weave dribble/ }))
    click(/Close details/)
    click(/^Done/)
    fireEvent.click(screen.getAllByRole('button', { name: /More Rounds/ })[0]) // first item: warm-up gets 2 rounds
    click(/^Save$/)
    // lands on the new session's detail, and the original is unchanged in the library
    expect(screen.getByRole('heading', { name: /\(mine\)/ })).toBeTruthy()
    expect(screen.getByText(/Cone weave dribble/)).toBeTruthy()
    const mine = JSON.parse(localStorage.getItem('mySessions') || '[]')
    expect(mine).toHaveLength(1)
    expect(mine[0].items.at(-2)).toEqual({ ex: 'cone-weave' }) // added before the cool-down
    expect(mine[0].items.at(-1).ex).toMatch(/cool-down/)
    expect(mine[0].items[0].rounds).toBe(2)
    click(/^Back$/)
    expect(screen.getByRole('heading', { name: /^Sessions$/i })).toBeTruthy()
    expect(screen.getAllByRole('button', { name: /Wall passing, weak foot & shooting/ })).toHaveLength(2)
  })

  test('gym sessions show reps', () => {
    render(<App />)
    click(/All sessions/)
    click(/Gym: lower body \+ power/)
    expect(screen.getByText(/4 × 5 reps · 2:30 rest/)).toBeTruthy()
  })

  test('More menu: Make it yours, Exercises, Sessions and Settings; Exercises opens an exercise and can build a session', () => {
    render(<App />)
    expect(screen.queryByRole('button', { name: /^Settings$/ })).toBeNull() // the gear and the brush are gone from the header
    fireEvent.click(screen.getByRole('button', { name: /^More$/ }))
    expect(screen.getAllByRole('menuitem').map((m) => m.textContent)).toEqual(['Make it yours', 'Exercises', 'Sessions', 'Settings'])
    fireEvent.click(screen.getByRole('menuitem', { name: 'Exercises' }))
    expect(screen.getByRole('heading', { name: /^Exercises$/i })).toBeTruthy()
    fireEvent.click(screen.getAllByRole('button', { name: /Jog \+ dynamic leg swings/i })[0])
    expect(screen.getByRole('dialog', { name: /Jog \+ dynamic leg swings/i })).toBeTruthy()
    fireEvent.keyDown(document, { key: 'Escape' })
    click(/\+ Build a session/); click(/Build your own/)
    expect(screen.getByText('Library')).toBeTruthy() // the session builder opens on its exercise picker
  })

  test('settings: edit player changes name, positions and team colour', () => {
    render(<App />)
    more(/^Settings$/)
    click(/Edit player/)
    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Jordan' } })
    click(/^Next$/)
    fireEvent.click(screen.getAllByRole('button', { name: /Centre-back/ })[0]) // on the pitch, next to the winger already picked
    click(/^Next$/)
    click(/^left$/i)
    click(/^Next$/) // level
    click(/^Next$/) // goals
    click(/^Next$/) // card goal
    click(/^Next$/) // games
    click(/^Saturday$/)
    click(/^Next$/) // season
    click(/^Next$/) // same day
    click(/^Next$/) // gym
    click(/^Next$/) // where you train
    click(/^Next$/)
    click(/^Blue$/)
    expect(document.documentElement.dataset.accent).toBe('blue')
    click(/^Done/)
    expect(getProfile()).toMatchObject({ name: 'Jordan', positions: ['winger', 'cb'], foot: 'left', accent: 'blue' })
    expect(JSON.parse(localStorage.getItem('games') || '[]').map((g: { day: number }) => g.day)).toContain(5)
    expect(screen.getByText(/Jordan/)).toBeTruthy()
  })

  test('photos: upload your own role model photo, it replaces the app photo, remove it again', async () => {
    render(<App />)
    more(/^Make it yours$/)
    const input = screen.getByLabelText('Add Home hero photo')
    fireEvent.change(input, { target: { files: [new File(['x'], 'idol.jpg', { type: 'image/jpeg' })] } })
    const removeBtn = await screen.findByRole('button', { name: 'Remove Home hero photo' })
    expect(screen.getByLabelText('Replace Home hero photo')).toBeTruthy()
    fireEvent.click(removeBtn)
    await waitFor(() => expect(screen.getByLabelText('Add Home hero photo')).toBeTruthy())
  })

  test('first run: the tour walks through the buttons once, skip ends it, Settings replays it', async () => {
    localStorage.removeItem('tour:seen')
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({ left: 20, top: 20, right: 60, bottom: 60, width: 40, height: 40, x: 20, y: 20, toJSON() {} } as DOMRect)
    const box = () => within(screen.getByRole('dialog'))
    const showing = (title: string) => waitFor(() => expect(box().getByRole('heading').textContent).toBe(title))
    const { unmount } = render(<App />)
    await screen.findByRole('dialog', {}, { timeout: 2000 })
    await showing('Your streak')
    fireEvent.click(box().getByRole('button', { name: 'Next' }))
    await showing('Profile')
    fireEvent.click(box().getByRole('button', { name: 'Skip tour' }))
    expect(screen.queryByRole('dialog')).toBeNull()
    unmount()
    render(<App />)
    await new Promise((r) => setTimeout(r, 1100))
    expect(screen.queryByRole('dialog')).toBeNull() // seen: not again
    more(/^Settings$/)
    click(/Show the app tour/)
    for (const title of ['Your streak', 'Profile', 'Your week', 'Kick off', 'Friends']) {
      await showing(title)
      fireEvent.click(box().getByRole('button', { name: 'Next' }))
    }
    await showing('More')
    fireEvent.click(box().getByRole('button', { name: "Let's go" }))
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  test('How rating works: the guide, the goal window (gold 75 by default) and the full table', () => {
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: /^Profile$/ }))
    click(/^How rating works$/)
    expect(screen.getByRole('dialog', { name: 'How your rating works' })).toBeTruthy()
    expect(screen.getByText('75 is an average pro.')).toBeTruthy()
    click(/What does my rating mean\?/)
    expect(screen.getByText(/Do a rating session first/)).toBeTruthy() // not rated yet
    expect(screen.getByRole('button', { name: 'Gold 75' }).getAttribute('aria-pressed')).toBe('true')
    click(/^Top 85$/)
    expect(getProfile().goal).toBe(85)
    fireEvent.click(screen.getAllByRole('button', { name: 'Close' }).at(-1)!) // the window's own Close
    click(/^Full table$/)
    expect(screen.getByRole('dialog', { name: 'Full table' })).toBeTruthy()
    expect(screen.getByText('3.11 s')).toBeTruthy() // the 20 m sprint that earns a 75
  })

  test('rating session: three tests rate the player, the card is revealed and kept', () => {
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: /^Profile$/ }))
    click(/Start rating session/)
    click(/Start warm-up/) // the guided warm-up: six steps, then the tests
    for (let k = 0; k < 5; k++) click(/^Next$/)
    click(/Ready: start the tests/)
    fireEvent.change(screen.getByLabelText('Your result'), { target: { value: '3.3' } }) // PAC
    click(/Next test/)
    click(/^Skip$/) // DRI
    fireEvent.change(screen.getByLabelText('Your result'), { target: { value: '8' } }) // SHO
    click(/Next test/)
    fireEvent.change(screen.getByLabelText('Your result'), { target: { value: '24' } }) // PAS
    click(/Next test/)
    click(/^Skip$/) // DEF
    click(/^Skip$/) // PHY: last one finishes
    expect(screen.getByRole('heading', { name: /Gold card/ })).toBeTruthy()
    expect(getProfile().ratings?.stats).toEqual({ PAC: 62, SHO: 91, PAS: 88 })
    click(/^Done$/)
    expect(screen.getByText(/New rating session/)).toBeTruthy()
    // the card turns over to show every result of that session
    const card = screen.getByRole('button', { name: /Turn your card over/ })
    fireEvent.click(card)
    expect(card.getAttribute('aria-pressed')).toBe('true')
    expect(screen.getByText('3.3 s')).toBeTruthy()
    expect(screen.getByText('24 passes')).toBeTruthy()
  })

  test('invite: QR from Settings, and Train together on partner sessions', () => {
    render(<App />)
    more(/^Settings$/)
    click(/^Invite a friend$/)
    expect(screen.getByRole('img', { name: /QR code for .*invite=1/ })).toBeTruthy()
    click(/^Done$/)
    expect(screen.getByRole('heading', { name: /^Settings$/i })).toBeTruthy()
    click(/^Done$/)
    click(/All sessions/)
    click(/With a partner/)
    click(/Train together/)
    expect(screen.getByRole('heading', { name: /Train together/i })).toBeTruthy()
    click(/^Done$/)
    expect(screen.getByRole('heading', { name: /With a partner/i })).toBeTruthy()
  })

  test('website on iPhone: Install button opens the Add to Home Screen steps; hidden on desktop browsers', async () => {
    const { unmount } = render(<App />)
    expect(screen.queryByRole('button', { name: 'Install the app' })).toBeNull() // not a phone
    unmount()
    const ua = vi.spyOn(navigator, 'userAgent', 'get').mockReturnValue('Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)')
    render(<App />)
    click(/Install the app/)
    const sheet = await screen.findByRole('dialog', { name: 'Install the app' })
    expect(sheet.textContent).toMatch(/Add to Home Screen/)
    fireEvent.click(within(sheet).getByRole('button', { name: 'Got it' }))
    expect(screen.queryByRole('dialog', { name: 'Install the app' })).toBeNull()
    ua.mockRestore()
  })

  test('home: tapping a drill card shows that drill, Full session opens the session', () => {
    render(<App />)
    const card = screen.getAllByRole('button').find((b) => /× .*rest/.test(b.textContent ?? '') && b.closest('main'))!
    fireEvent.click(card)
    const sheet = screen.getByRole('dialog')
    expect(within(sheet).getByText('Rest')).toBeTruthy()
    fireEvent.click(within(sheet).getByRole('button', { name: 'Full session' }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(screen.getAllByRole('button', { name: /Start session|Kick off/i }).length).toBeGreaterThan(0)
  })

  test('week: Do it today makes a session today\'s; Change can set rest and go back to the plan', () => {
    render(<App />)
    click(/All sessions/)
    click(/Gym: explosive power/)
    click(/^Do it today$/)
    expect(screen.getByRole('heading', { name: /Gym: explosive power/i })).toBeTruthy() // home hero
    fireEvent.click(screen.getByRole('button', { name: /^Week$/ }))
    expect(screen.getAllByText('Changed').length).toBe(1)
    const today = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'][(new Date().getDay() + 6) % 7]
    expect(screen.queryByRole('button', { name: new RegExp(`^Change ${today}$`) })).toBeNull() // days change only in Edit
    click(/^Edit$/)
    click(new RegExp(`^Change ${today}$`))
    const sheet = screen.getByRole('dialog', { name: `Change ${today}` })
    fireEvent.click(within(sheet).getByRole('button', { name: 'Back to plan' }))
    expect(screen.queryByText('Changed')).toBeNull()
    expect(JSON.parse(localStorage.getItem('weekPlan') || '{}')).toEqual({})
  })

  test('week: on Sunday next week shows below, and changing a day there saves next week\'s date', () => {
    vi.useFakeTimers({ toFake: ['Date'] })
    vi.setSystemTime(new Date('2026-11-22T18:00:00')) // a Sunday
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: /^Week$/ }))
    const next = screen.getByRole('region', { name: 'Next week' })
    expect(within(next).getByText(/from Mon 23 Nov/)).toBeTruthy()
    click(/^Edit$/)
    click(/^Change next Tuesday$/)
    fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: /^Rest/ }))
    expect(JSON.parse(localStorage.getItem('weekPlan') || '{}')).toEqual({ '2026-11-24': { rest: true } })
  })

  test('builder: an exercise can be moved up with the grip (keyboard), and the order is saved', () => {
    render(<App />)
    click(/All sessions/)
    click(/Build a session/); click(/Build your own/)
    click(/^Add Juggling$/)
    click(/^Add Toe taps$/)
    click(/^Done/)
    const grip = screen.getByRole('button', { name: /Reorder Toe taps/ })
    fireEvent.keyDown(grip, { key: 'ArrowUp' })
    fireEvent.change(screen.getByLabelText(/Session name/), { target: { value: 'Ball work' } })
    click(/^Save$/)
    const mine = JSON.parse(localStorage.getItem('mySessions') || '[]')
    expect(mine[0].items.map((x: { ex: string }) => x.ex)).toEqual(['toe-taps', 'juggling'])
  })

  test('a session survives a reload: Resume continues from the same drill; ending early still saves it', () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'setInterval', 'clearTimeout', 'clearInterval', 'Date'] })
    const first = render(<App />)
    click(/All sessions/)
    click(/Close control & 1v1/)
    click(/Start session/)
    act(() => { vi.advanceTimersByTime(1200) })
    click(/^Skip$/)
    click(/^Skip$/)
    act(() => { vi.advanceTimersByTime(70_000) }) // train a bit
    const where = stepName()
    first.unmount() // iOS closes the app
    render(<App />)
    expect(screen.getByRole('region', { name: 'Unfinished session' })).toBeTruthy()
    click(/^Resume$/)
    expect(stepName()).toBe(where)
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    click(/End session/)
    const history = JSON.parse(localStorage.getItem('history') || '[]')
    expect(history.at(-1).title).toBe('Close control & 1v1')
    expect(history.at(-1).minutes).toBeGreaterThanOrEqual(1)
    expect(localStorage.getItem('activeSession')).toBeNull()
  })

  test('laptop: the website shows the phone app in a frame with a QR code', () => {
    vi.stubGlobal('matchMedia', (q: string) => ({ matches: q.includes('min-width: 1024px'), addEventListener() {}, removeEventListener() {} }))
    expect(showPhoneFrame()).toBe(true)
    render(<PhoneFrame />)
    expect(screen.getByTitle('Football Personal Coach').getAttribute('src')).toMatch(/[?&]app=1/)
    expect(screen.getByRole('img', { name: /open the app on your phone/ })).toBeTruthy()
  })
  test('new session: a template opens in the builder as your own copy', () => {
    render(<App />)
    more(/Sessions/)
    click(/\+ Build a session/)
    expect(screen.getByText(/Personal trainer|A personal trainer/i)).toBeTruthy() // coming soon
    click(/Use a template/)
    fireEvent.click(screen.getByRole('tab', { name: /Football/ }))
    click(/^Touches/)
    expect((screen.getByLabelText(/Session name/i) as HTMLInputElement).value).toMatch(/Touches \(mine\)/)
  })
})

