import { useRef, useState, type ReactNode, type PointerEvent } from 'react'
import { useSheet } from '../lib/useSheet'
import { t } from '../i18n'

// Bottom sheet: dimmed backdrop (tap to close), Escape closes, the page behind stays put.
// A close button sits top right; the grab handle at the top pulls the sheet down to close it (past ~110px or a quick flick).
export function Sheet({ label, onClose, children, className = 'px-5 pt-5' }: { label: string; onClose: () => void; children: ReactNode; className?: string }) {
  useSheet(onClose)
  const [dy, setDy] = useState(0)
  const drag = useRef<{ y: number; t: number } | null>(null)
  const down = (e: PointerEvent) => { drag.current = { y: e.clientY, t: Date.now() }; e.currentTarget.setPointerCapture(e.pointerId) }
  const move = (e: PointerEvent) => { if (drag.current) setDy(Math.max(0, e.clientY - drag.current.y)) }
  const up = (e: PointerEvent) => {
    const d = drag.current; drag.current = null
    if (!d) return
    const dist = e.clientY - d.y, fast = dist / Math.max(1, Date.now() - d.t) > 0.6
    if (dist > 110 || (fast && dist > 30)) onClose(); else setDy(0)
  }
  return (
    <div className="fixed inset-0 z-50 flex items-end justify-center" role="dialog" aria-modal="true" aria-label={label}>
      <button aria-label={t('Close')} className="absolute inset-0 bg-black/60" style={{ opacity: Math.max(0.3, 1 - dy / 400) }} onClick={onClose} />
      <div className={`rise relative max-h-[90dvh] w-full max-w-xl overflow-y-auto overscroll-contain rounded-t-[28px] bg-surface pb-[max(16px,env(safe-area-inset-bottom))] ${className}`}
        style={{ transform: dy ? `translateY(${dy}px)` : undefined, transition: drag.current ? 'none' : 'transform 220ms var(--ease-out)' }}>
        <div className="sticky top-0 z-10 -mx-5 -mt-5 mb-1 flex h-9 touch-none items-center justify-center" onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up}>
          <span className="h-1.5 w-10 rounded-full bg-white/25" aria-hidden="true" />
        </div>
        <button onClick={onClose} aria-label={t('Close')}
          className="absolute right-3 top-2 z-20 grid h-9 w-9 place-items-center rounded-full bg-surface-2 text-lg leading-none text-muted active:scale-90">×</button>
        {children}
      </div>
    </div>
  )
}
