export function duration(seconds: number) {
  const whole = Math.max(0, Math.round(seconds))
  const h = Math.floor(whole / 3600)
  const m = Math.floor((whole % 3600) / 60)
  const s = whole % 60
  return h ? h + 'h ' + m + 'm' : m ? m + 'm ' + s + 's' : s + 's'
}

export function clock(seconds: number, precise = false) {
  const ms = Math.round(Math.max(0, seconds) * 1000)
  const parts = [Math.trunc(ms / 60000) % 60, Math.trunc(ms / 1000) % 60]
  if (ms >= 3600000) parts.unshift(Math.trunc(ms / 3600000))
  return parts.map(n => String(n).padStart(2, '0')).join(':') +
    (precise ? '.' + String(ms % 1000).padStart(3, '0') : '')
}

export function parseClock(value: string): number | null {
  const text = value.trim()
  if (!/^(?:\d+:){0,2}\d+(?:\.\d{1,3})?$/.test(text)) return null
  const parts = text.split(':').map(Number)
  if (parts.slice(1).some(n => n >= 60)) return null
  return parts.reduce((t, n) => 60 * t + n, 0)
}

export const folderName = (path: string) => path.split(/[\\/]/).filter(Boolean).at(-1) || path

export function message(error: unknown) {
  if (error instanceof TypeError && /fetch|network/i.test(error.message))
    return 'The local server is unavailable. Check that AudioGrep is running.'
  return error instanceof Error ? error.message : 'Something interrupted the request. Please try again.'
}

export function normalize(text: string) {
  return text.normalize('NFKC').toLowerCase().replace(/[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06edـ]/g, '')
    .replace(/[أإآٱ]/g, 'ا').replace(/[٠-٩]/g, n => String(n.charCodeAt(0) - 1632))
    .replace(/[۰-۹]/g, n => String(n.charCodeAt(0) - 1776))
    .replace(/[^\p{L}\p{N}]/gu, '')
}
