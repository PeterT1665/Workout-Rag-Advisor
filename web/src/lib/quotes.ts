// ARCHIVED (1 Dec 2026): motivation quotes are switched off in the app (Peter's call); nothing imports this file.
// To bring them back: use nextQuote() in App.tsx (preroll), PlayerView (rest) and the Settings toggle `cards`.
import { pickNoRepeat } from './logic'
import { loadQuotes } from './storage'
import { t } from '../i18n'

let last: string | null = null
export function nextQuote() {
  const q = pickNoRepeat(loadQuotes(), last) ?? ''
  last = q
  return t(q) // the built-in quotes are translated; your own stay as you wrote them
}
