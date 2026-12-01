import { useRef, useState, type ReactNode, type PointerEvent, type FormEvent } from 'react'
import { useSheet } from '../lib/useSheet'
import { t } from '../i18n'

// The panel of a bottom sheet: rounded top, scrolls inside, and a grab handle at the very top that pulls it down to close
// (past ~110px or a quick flick). No close button: a clean sheet. Every sheet in the app uses this panel.
export function SheetPanel({ onClose, className = '', as = 'div', onSubmit, children }: {
  onClose: () => void; className?: string; as?: 'div' | 'form'; onSubmit?: (e: FormEvent) => void; children: ReactNode
}) {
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
  const Tag = as
  return (
    <Tag onSubmit={onSubmit} className={`rise relative w-full max-w-xl overflow-y-auto overscroll-contain rounded-t-[28px] bg-surface ${className}`}
      style={{ transform: dy ? `translateY(${dy}px)` : undefined, transition: drag.current ? 'none' : 'transform 220ms var(--ease-out)' }}>
      <div className="sticky top-0 z-10 h-0">
        <div className="absolute top-0 left-1/2 flex h-8 w-28 -translate-x-1/2 touch-none items-start justify-center pt-2.5" onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up}>
          <span className="h-1.5 w-10 rounded-full bg-white/30" aria-hidden="true" />
        </div>
      </div>
      {children}
    </Tag>
  )
}

// Bottom sheet: dimmed backdrop (tap to close), Escape closes, the page behind stays put.
export function Sheet({ label, onClose, children, className = 'px-5 pt-8' }: { label: string; onClose: () => void; children: ReactNode; className?: string }) {
  useSheet(onClose)
  return (
    <div className="fixed inset-0 z-50 flex items-end justify-center" role="dialog" aria-modal="true" aria-label={label}>
      <button aria-label={t('Close')} className="absolute inset-0 bg-black/60" onClick={onClose} />
      <SheetPanel onClose={onClose} className={`max-h-[90dvh] pb-[max(16px,env(safe-area-inset-bottom))] ${className}`}>{children}</SheetPanel>
    </div>
  )
}
