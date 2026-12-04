import { useRef, useState, type ReactNode } from 'react'
import { useAnimate, useReducedMotion } from 'motion/react'
import { KINDS } from './WeekChart'
import { t } from '../i18n'

export type CardKind = 'football' | 'gym' | 'recovery' | 'home' | 'match' | 'rating'
const colorOf = (k: CardKind) => KINDS.find((x) => x.id === k)?.color ?? (k === 'match' ? '#2fd6a0' : '#ffc21a')

export function KindIcon({ kind, className = 'h-6 w-6' }: { kind: CardKind; className?: string }) {
  if (kind === 'gym' || kind === 'home') return <svg viewBox="0 0 24 24" className={className} fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" aria-hidden="true"><path d="M6.5 7v10M17.5 7v10M3.5 9.5v5M20.5 9.5v5M6.5 12h11" /></svg>
  if (kind === 'recovery') return <svg viewBox="0 0 24 24" className={className} fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M5 19c0-8 6-13 14-14-1 8-6 14-14 14Zm0 0 7-7" /></svg>
  if (kind === 'rating') return <svg viewBox="0 0 24 24" className={className} fill="none" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" aria-hidden="true"><path d="M12 3 4.5 6v6c0 4.5 3.2 7.8 7.5 9 4.3-1.2 7.5-4.5 7.5-9V6L12 3Z" /></svg>
  return <svg viewBox="0 0 24 24" className={className} fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><circle cx="12" cy="12" r="8.5" /><path d="m12 8 3 2.2-1.1 3.6h-3.8L9 10.2 12 8Zm0 0V3.6m3 6.6 4.6-1.4m-5.7 5 2.8 3.9m-6.6-3.9-2.8 3.9M9 10.2 4.4 8.8" strokeLinejoin="round" /></svg>
}

// A card for one session: the day's photo, darkened so the words read, or the kind's colour when there is no photo.
// fit 'contain' shows the whole photo (a blurred copy fills the edges) instead of cropping it to the card.
// ratio (width / height) sets the card's shape from the photo itself, so a cover crop has no bars and almost no crop.
export function PhotoFace({ kind, photo, title, sub, dim = false, fit = 'cover', aspect = 'aspect-square', ratio, children }: { kind: CardKind; photo?: string; title: string; sub?: string; dim?: boolean; fit?: 'cover' | 'contain'; aspect?: string; ratio?: number; children?: ReactNode }) {
  const c = colorOf(kind)
  return (
    <div className={`relative ${ratio ? '' : aspect} w-full overflow-hidden rounded-[22px] text-left text-white ${dim ? 'opacity-60' : ''}`}
      style={{ background: photo ? '#111' : `linear-gradient(150deg, ${c}, ${c}55 70%, #161618)`, ...(ratio ? { aspectRatio: String(ratio) } : {}) }}>
      {photo && fit === 'contain' && <img src={photo} alt="" className="absolute inset-0 h-full w-full scale-110 object-cover opacity-60 blur-xl" />}
      {photo && <img src={photo} alt="" className={`absolute inset-0 h-full w-full ${fit === 'contain' ? 'object-contain' : 'object-cover object-[center_30%]'}`} />}
      <div className="absolute inset-0 bg-gradient-to-t from-black/85 via-black/35 to-black/15" />
      <span className="absolute top-2.5 left-2.5 grid h-8 w-8 place-items-center rounded-full bg-black/45" style={{ color: photo ? '#fff' : c }}><KindIcon kind={kind} className="h-[18px] w-[18px]" /></span>
      {children}
      <span className="absolute inset-x-3 bottom-3">
        <span className="line-clamp-2 block font-display text-[15px] uppercase leading-tight">{title}</span>
        {sub && <span className="mt-0.5 block truncate text-xs text-white/75">{sub}</span>}
      </span>
    </div>
  )
}

// The same card, tap either side to turn it over: the front is the photo, the back the session's log. It turns edge-on,
// swaps sides, then turns back (no 3D back faces: iPhone Safari lets the front show through while it turns).
export function FlipPhotoCard({ front, back, label, aspect = 'aspect-square', ratio }: { front: ReactNode; back: ReactNode; label: string; aspect?: string; ratio?: number }) {
  const [over, setOver] = useState(false)
  const [scope, animate] = useAnimate()
  const reduce = useReducedMotion()
  const busy = useRef(false)
  const flip = async () => {
    if (busy.current) return
    busy.current = true
    if (!reduce && scope.current) await animate(scope.current, { rotateY: 90, scale: 0.97 }, { duration: 0.14, ease: 'easeIn' })
    setOver((o) => !o)
    if (!reduce && scope.current) await animate(scope.current, { rotateY: [-90, 0], scale: [0.97, 1] }, { duration: 0.2, ease: 'easeOut' })
    busy.current = false
  }
  return (
    <div className="[perspective:1200px]">
      <div ref={scope} role="button" tabIndex={0} onClick={() => void flip()} onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); void flip() } }}
        aria-label={over ? t('Turn back to the photo') : t('{title}: tap for the log', { title: label })}
        className="cursor-pointer touch-manipulation select-none [-webkit-tap-highlight-color:transparent]">
        {over
          ? <div className={`relative ${ratio ? '' : aspect} w-full overflow-hidden rounded-[22px] bg-[#2a2625] text-left text-white`} style={ratio ? { aspectRatio: String(ratio) } : undefined}><div className="absolute inset-0 flex flex-col p-3.5">{back}</div></div>
          : front}
      </div>
    </div>
  )
}
