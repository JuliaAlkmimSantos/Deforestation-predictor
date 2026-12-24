import { en } from '@/content/en'
import { pt } from '@/content/pt'
import type { Dict, Locale } from '@/content/types'

export const locales: Locale[] = ['en', 'pt']

export const author = 'Julia Alkmim Lessa Santos'
export const github = 'https://github.com/JuliaAlkmimSantos/Deforestation-predictor'
/** Fill in to show the LinkedIn link in the footer. */
export const linkedin = 'https://www.linkedin.com/in/j%C3%BAlia-alkmim'
export const thesisPdf = '/thesis.pdf'

export function getDict(locale: Locale): Dict {
  return locale === 'pt' ? pt : en
}

/** Build a path for a locale: English lives at the root, Portuguese under /pt. */
export function localePath(locale: Locale, path: string): string {
  const clean = path.startsWith('/') ? path : `/${path}`
  if (locale === 'en') return clean === '/' ? '/' : clean
  return clean === '/' ? '/pt' : `/pt${clean}`
}

export function otherLocale(locale: Locale): Locale {
  return locale === 'en' ? 'pt' : 'en'
}
