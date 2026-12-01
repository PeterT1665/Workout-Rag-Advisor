import { useState } from 'react'
import { Button, Screen, Title, TopBar } from '../components/ui'
import { DumbbellIcon, BallIcon } from '../components/icons'
import { sessionMinutes } from '../lib/logic'
import { templateFor, toSession, type Template } from '../lib/library'
import { FOOTBALL_TEMPLATES, GYM_TEMPLATES, TEMPLATE_NAMES } from '../lib/templates'
import { t } from '../i18n'

// "New session": build your own from the exercise list, start from a template (gym or football) and tailor it, or ask the coach.
export function NewSession({ onBack, onOwn, onTemplate, onCoach }: {
  onBack: () => void; onOwn: () => void; onTemplate: (tpl: Template) => void; onCoach: () => void
}) {
  const [step, setStep] = useState<'choose' | 'templates'>('choose')
  const [sport, setSport] = useState<'gym' | 'football'>('gym')
  if (step === 'templates') {
    const ids = sport === 'gym' ? GYM_TEMPLATES : FOOTBALL_TEMPLATES
    const list = ids.map((id) => templateFor(id)).filter((x): x is Template => !!x)
    return (
      <Screen>
        <TopBar left={<Title>{t('Use a template')}</Title>} right={<Button variant="ghost" size="sm" onClick={() => setStep('choose')}>{t('Back')}</Button>} />
        <div role="tablist" className="mb-4 grid grid-cols-2 gap-2">
          {(['gym', 'football'] as const).map((s) => (
            <button key={s} role="tab" aria-selected={sport === s} onClick={() => setSport(s)}
              className={`min-h-12 rounded-full font-display text-sm uppercase active:scale-[0.97] ${sport === s ? 'bg-red text-on-red' : 'bg-surface text-ink'}`}>{s === 'gym' ? t('Gym') : t('Football')}</button>
          ))}
        </div>
        <ul className="m-0 flex list-none flex-col gap-3 p-0">
          {list.map((tpl) => (
            <li key={tpl.id}>
              <button onClick={() => onTemplate(tpl)} className="w-full rounded-[20px] bg-surface p-4 text-left transition-[transform,background-color] duration-150 ease-snap hover:bg-surface-2 active:scale-[0.98]">
                <span className="flex items-start justify-between gap-3">
                  <span className="font-display text-lg uppercase leading-tight">{t(TEMPLATE_NAMES[tpl.id] ?? tpl.title)}</span>
                  <span className="shrink-0 font-display text-lg tabular-nums">{t('{n} min', { n: sessionMinutes(toSession(tpl)) })}</span>
                </span>
                <span className="mt-1 block text-sm text-muted">{tpl.summary}</span>
              </button>
            </li>
          ))}
        </ul>
        <p className="m-0 mt-4 text-center text-sm text-muted">{t('It opens as your own copy: change anything, then save.')}</p>
      </Screen>
    )
  }
  const card = 'flex w-full items-center gap-4 rounded-[22px] bg-surface p-4 text-left transition-[transform,background-color] duration-150 ease-snap hover:bg-surface-2 active:scale-[0.98]'
  return (
    <Screen>
      <TopBar left={<Title>{t('New session')}</Title>} right={<Button variant="ghost" size="sm" onClick={onBack}>{t('Back')}</Button>} />
      <ul className="m-0 flex list-none flex-col gap-3 p-0">
        <li><button onClick={onOwn} className={card}>
          <span className="grid h-12 w-12 shrink-0 place-items-center rounded-full bg-surface-2"><DumbbellIcon className="h-6 w-6" /></span>
          <span><span className="block font-display text-lg uppercase">{t('Build your own')}</span><span className="block text-sm text-muted">{t('Browse every exercise and pick.')}</span></span>
        </button></li>
        <li><button onClick={() => setStep('templates')} className={card}>
          <span className="grid h-12 w-12 shrink-0 place-items-center rounded-full bg-surface-2"><BallIcon className="h-7 w-7" /></span>
          <span><span className="block font-display text-lg uppercase">{t('Use a template')}</span><span className="block text-sm text-muted">{t('Upper, legs, push, pull, touches, finishing and more. Then tailor it.')}</span></span>
        </button></li>
        <li><button onClick={onCoach} className={card}>
          <span className="grid h-12 w-12 shrink-0 place-items-center rounded-full bg-surface-2 text-xl" aria-hidden="true">💬</span>
          <span><span className="block font-display text-lg uppercase">{t('Chat with our coach')}</span><span className="block text-sm text-muted">{t('Tell the AI coach what you need.')}</span></span>
        </button></li>
        <li><div aria-disabled="true" className={`${card} opacity-60`}>
          <span className="grid h-12 w-12 shrink-0 place-items-center rounded-full bg-surface-2 text-xl" aria-hidden="true">🧑‍🏫</span>
          <span><span className="block font-display text-lg uppercase">{t('A personal trainer')}</span><span className="block text-sm text-muted">{t('Coming soon.')}</span></span>
        </div></li>
      </ul>
    </Screen>
  )
}
