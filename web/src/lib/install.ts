// "Install the app" (Add to Home Screen). iPhone has no install prompt, so we show the steps; Android/Chrome
// fires beforeinstallprompt, which we keep so our button can open the system prompt.
type PromptEvent = Event & { prompt: () => Promise<void>; userChoice: Promise<{ outcome: string }> }
let deferred: PromptEvent | null = null

if (typeof window !== 'undefined') {
  window.addEventListener('beforeinstallprompt', (e) => { e.preventDefault(); deferred = e as PromptEvent })
  window.addEventListener('appinstalled', () => { deferred = null })
}

export const isIOS = () => typeof navigator !== 'undefined' &&
  (/iP(hone|od|ad)/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1))

export function isInstalled() {
  if (typeof navigator === 'undefined') return true
  return (navigator as Navigator & { standalone?: boolean }).standalone === true ||
    (typeof matchMedia === 'function' && matchMedia('(display-mode: standalone)').matches)
}

// The browser inside another app (TikTok, Instagram, Messenger, LinkedIn...): it can't add to the Home Screen, so the player has to
// open the page in the real browser first. Returns the app's name ('this app' when it is a browser view we can't name), or null in a
// normal browser. Known apps first, then the two tells every in-app view has: an iPhone web view has no "Safari/" token in its
// user agent (Safari, Chrome and Firefox on iOS all do), and an Android web view says "; wv)".
export function inAppBrowser(ua = typeof navigator === 'undefined' ? '' : navigator.userAgent): string | null {
  if (/musical_ly|BytedanceWebview|TikTok|trill/i.test(ua)) return 'TikTok'
  if (/Instagram/i.test(ua)) return 'Instagram'
  if (/Messenger|Orca-Android|FBAN\/Messenger/i.test(ua)) return 'Messenger'
  if (/FBAN|FBAV|FB_IAB|FBIOS/i.test(ua)) return 'Facebook'
  if (/Snapchat/i.test(ua)) return 'Snapchat'
  if (/LinkedInApp/i.test(ua)) return 'LinkedIn'
  if (/\bLine\//i.test(ua)) return 'LINE'
  if (/Zalo/i.test(ua)) return 'Zalo'
  if (/MicroMessenger/i.test(ua)) return 'WeChat'
  if (/Twitter|TwitterAndroid/i.test(ua)) return 'X'
  if (/Pinterest/i.test(ua)) return 'Pinterest'
  if (/GSA\//i.test(ua)) return 'Google'
  if (/iP(hone|od|ad)/.test(ua) && !/Safari\//.test(ua)) return 'this app'
  if (/Android/.test(ua) && /; wv\)/.test(ua)) return 'this app'
  return null
}

// Try to leave the in-app view for the real browser. Android: an intent link opens Chrome straight away. iPhone: x-safari-https opens
// Safari from many in-app views (not all), so the steps stay on screen as the fallback. Returns false when we can't even try.
export function openInBrowser(href = typeof location === 'undefined' ? '' : location.href): boolean {
  try {
    const u = new URL(href)
    if (/Android/i.test(navigator.userAgent)) {
      location.href = `intent://${u.host}${u.pathname}${u.search}#Intent;scheme=${u.protocol.replace(':', '')};package=com.android.chrome;S.browser_fallback_url=${encodeURIComponent(href)};end`
      return true
    }
    if (isIOS()) { location.href = `x-safari-${u.protocol.replace(':', '')}://${u.host}${u.pathname}${u.search}${u.hash}`; return true }
  } catch { /* a bad address: nothing to open */ }
  return false
}

// Phones and tablets that are not running the installed app yet.
export const canInstall = () => !isInstalled() && (isIOS() || /Android/.test(navigator.userAgent) || deferred !== null)

export async function systemPrompt(): Promise<boolean> {
  if (!deferred) return false
  await deferred.prompt()
  const { outcome } = await deferred.userChoice
  deferred = null
  return outcome === 'accepted'
}
