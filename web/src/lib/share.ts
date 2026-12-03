// Share pictures, Strava-style: the stats stacked in the middle, your streak big under them, then your name and number.
// Three looks: a sticker (transparent, to drop on your own Instagram story photo), black, or on the day's photo.
// Drawn on the phone; nothing is uploaded unless you share the picture.
import type { Graphic, ShareItem } from './shareStats'
import { FIRE, type FlameTone } from '../components/icons'

export type { ShareItem } from './shareStats'
export type Look = 'sticker' | 'black' | 'photo'
export type ShareOpts = { look: Look; photo?: HTMLImageElement | null; streak: number; games?: { wins: number; unbeaten: number }; accent: string; dateLabel: string; player?: { name: string; number: number } }

export const W = 1080, H = 1920 // a phone story
const FLAME = 'M12 1.8c.6 3.1-1 4.9-2.6 6.6C7.8 10.1 6 12 6 15a6 6 0 0 0 12 0c0-2.4-1.1-4.3-2.3-5.8-.2 1.3-.8 2.3-1.8 2.9.3-3.9-.9-7.6-1.9-10.3Z'
const FLAME_IN = 'M12 12.2c-.3 1.4-1.1 2.1-1.8 2.8-.6.6-1 1.2-1 2.1a2.8 2.8 0 0 0 5.6 0c0-1.2-.6-2.1-1.3-2.8-.2.6-.6 1-1.1 1.2.1-1.2 0-2.3-.4-3.3Z'
// A social-app type (close to what Instagram uses), loaded only when a share picture is drawn.
const FONT = '"Plus Jakarta Sans Variable", system-ui, sans-serif'
let fontReady: Promise<unknown> | null = null
function loadFont() {
  fontReady ??= import('@fontsource-variable/plus-jakarta-sans').then(() => Promise.all([document.fonts?.load(`800 100px ${FONT}`), document.fonts?.load(`600 40px ${FONT}`)])).catch(() => null)
  return fontReady
}
export function flame(x: CanvasRenderingContext2D, cx: number, top: number, size: number, tone: FlameTone | 'off' = 'plan') {
  const [a, b, c] = FIRE[tone]
  x.save(); x.translate(cx - size / 2, top); x.scale(size / 24, size / 24)
  const g = x.createLinearGradient(0, 24, 0, 0); g.addColorStop(0, a); g.addColorStop(1, b)
  x.fillStyle = g; x.fill(new Path2D(FLAME)); x.fillStyle = c; x.fill(new Path2D(FLAME_IN)); x.restore()
}

function fit(x: CanvasRenderingContext2D, text: string, max: number, px: number, weight: number, font: string) {
  let size = px
  x.font = `${weight} ${size}px ${font}`
  while (x.measureText(text).width > max && size > 40) { size -= 4; x.font = `${weight} ${size}px ${font}` }
  return size
}
const round = (x: CanvasRenderingContext2D, rx: number, ry: number, w: number, h: number, r: number) => { x.beginPath(); x.roundRect(rx, ry, w, h, Math.min(r, w / 2, h / 2)); x.fill() }

function drawGraphic(x: CanvasRenderingContext2D, g: Graphic, cx: number, top: number, accent: string, ink: string) {
  if (g.type === 'shots') {
    // the goal: corner shots sit in the goal's corners (accent), other shots on target across the middle (white), misses outside the frame (faded)
    const gw = 560, gh = 220, gx = cx - gw / 2, gy = top + 40
    x.strokeStyle = ink; x.lineWidth = 12; x.lineCap = 'round'
    x.beginPath(); x.moveTo(gx, gy + gh); x.lineTo(gx, gy); x.lineTo(gx + gw, gy); x.lineTo(gx + gw, gy + gh); x.stroke()
    const corners = Math.min(g.corners, g.onTarget, 16), mid = Math.min(Math.max(0, g.onTarget - corners), 24), off = Math.min(Math.max(0, g.shots - g.onTarget), 16)
    const r = 17
    // four corners (top-left, top-right, bottom-left, bottom-right): each takes a tight cluster of dots, in turn
    const spots: [number, number, number, number][] = [[gx + 36, gy + 36, 1, 1], [gx + gw - 36, gy + 36, -1, 1], [gx + 36, gy + gh - 36, 1, -1], [gx + gw - 36, gy + gh - 36, -1, -1]]
    const slots: [number, number][] = [[0, 0], [1, 0], [0, 1], [1, 1], [2, 0], [0, 2]]
    x.fillStyle = accent
    for (let i = 0; i < corners; i++) { const [sx, sy, dx, dy] = spots[i % 4], [a1, b1] = slots[Math.floor(i / 4) % slots.length]; x.beginPath(); x.arc(sx + dx * a1 * 40, sy + dy * b1 * 40, r, 0, Math.PI * 2); x.fill() }
    // on target (not in a corner): solid white, so the corner shots (accent colour) stand out (Peter 03/12)
    x.fillStyle = '#fff'
    for (let i = 0; i < mid; i++) { x.beginPath(); x.arc(cx - 120 + (i % 5) * 60, gy + 70 + Math.floor(i / 5) * 46, r - 3, 0, Math.PI * 2); x.fill() }
    x.save(); x.globalAlpha = 0.35; x.fillStyle = ink
    for (let i = 0; i < off; i++) { const left = i % 2 === 0, k = Math.floor(i / 2); x.beginPath(); x.arc(left ? gx - 50 - (k % 2) * 40 : gx + gw + 50 + (k % 2) * 40, gy + 20 + Math.floor(k / 2) * 60, r - 4, 0, Math.PI * 2); x.fill() }
    x.restore()
  } else if (g.type === 'card') {
    // the six card stats as bars out of 99
    const rows = g.rows.slice(0, 6), rh = 46
    rows.forEach((row, i) => {
      const y = top + i * rh
      x.fillStyle = ink; x.font = `800 30px ${FONT}`; x.textAlign = 'left'; x.fillText(row.label, cx - 300, y + 30)
      x.save(); x.globalAlpha = 0.18; round(x, cx - 200, y + 10, 420, 22, 11); x.restore()
      x.fillStyle = accent; round(x, cx - 200, y + 10, (420 * row.value) / 99, 22, 11)
      x.fillStyle = ink; x.textAlign = 'right'; x.fillText(String(row.value), cx + 300, y + 30)
    })
  }
}

export async function drawShare(c: HTMLCanvasElement, item: ShareItem, o: ShareOpts) {
  await loadFont()
  c.width = W; c.height = H
  const x = c.getContext('2d')!
  x.clearRect(0, 0, W, H)
  const ink = o.look === 'black' ? '#f3ede4' : '#ffffff'
  if (o.look === 'black') { x.fillStyle = '#000'; x.fillRect(0, 0, W, H) }
  if (o.look === 'photo') {
    if (o.photo) {
      const s = Math.max(W / o.photo.width, H / o.photo.height), w = o.photo.width * s, h = o.photo.height * s
      x.drawImage(o.photo, (W - w) / 2, (H - h) / 2, w, h)
    } else { x.fillStyle = '#111'; x.fillRect(0, 0, W, H) }
    x.fillStyle = 'rgba(0,0,0,.38)'; x.fillRect(0, 0, W, H)
  }
  if (o.look !== 'black') { x.shadowColor = 'rgba(0,0,0,.35)'; x.shadowBlur = 16 }
  const cx = W / 2
  x.textAlign = 'center'; x.textBaseline = 'alphabetic'; x.fillStyle = ink

  // three stats, label over number, like a Strava card
  let y = 360
  for (const s of item.stats.slice(0, 3)) {
    x.font = `600 44px ${FONT}`; x.fillText(s.label, cx, y)
    const size = fit(x, s.value, W - 140, 128, 800, FONT)
    x.fillText(s.value, cx, y + size + 4)
    y += size + 120
  }
  // the streak is the highlight: big when there's no other graphic, under it when there is (shot map, card);
  // then the player's name and number. No app name until there's a proper brand (Peter 24/11).
  const g = o.games ?? { wins: 0, unbeaten: 0 }
  const [n, tone] = item.kind === 'match' && o.games ? (g.wins > 1 ? [g.wins, 'wins' as const] : [g.unbeaten, 'unbeaten' as const]) : [o.streak, item.graphic.type === 'flame' && item.graphic.tone === 'off' ? 'off' as const : 'plan' as const]
  x.shadowBlur = o.look === 'black' ? 0 : 8
  const big = item.graphic.type === 'flame'
  if (!big) drawGraphic(x, item.graphic, cx, Math.max(y + 20, 900), o.accent, ink)
  x.shadowBlur = o.look === 'black' ? 0 : 16
  if (n > 0) streakMark(x, cx, big ? Math.max(y + 60, 1000) : 1470, big ? 1.3 : 0.55, n, tone, ink)
  if (o.player) {
    const who = `${o.player.name.toUpperCase()}  #${o.player.number}`
    fit(x, who, W - 200, 72, 800, FONT); x.textAlign = 'center'; x.fillStyle = ink
    x.fillText(who, cx, 1700)
  }
}

// The streak: a flame with the number beside it, scaled (1 = the big one).
function streakMark(x: CanvasRenderingContext2D, cx: number, top: number, k: number, n: number, tone: FlameTone | 'off', ink: string) {
  const fs = 300 * k, num = String(n)
  x.font = `800 ${240 * k}px ${FONT}`
  const nw = x.measureText(num).width, gap = 24 * k
  const left = cx - (fs * 0.62 + gap + nw) / 2
  flame(x, left + fs * 0.31, top, fs, tone)
  x.fillStyle = ink; x.textAlign = 'left'
  x.fillText(num, left + fs * 0.62 + gap, top + fs * 0.86)
  x.textAlign = 'center'
}

// Share the picture (phone share sheet: Instagram, WhatsApp...), or save it where sharing files isn't possible.
export async function sharePicture(c: HTMLCanvasElement, name: string) {
  const blob = await new Promise<Blob | null>((ok) => c.toBlob(ok, 'image/png'))
  if (!blob) return 'failed' as const
  const file = new File([blob], `${name}.png`, { type: 'image/png' })
  try {
    if (navigator.canShare?.({ files: [file] })) { await navigator.share({ files: [file] }); return 'shared' as const }
  } catch (e) { if ((e as Error).name === 'AbortError') return 'cancelled' as const }
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob); a.download = file.name
  document.body.appendChild(a); a.click(); a.remove()
  setTimeout(() => URL.revokeObjectURL(a.href), 4000)
  return 'saved' as const
}
