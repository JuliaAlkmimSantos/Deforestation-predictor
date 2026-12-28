'use client'

import Link from 'next/link'
import { useEffect, useState } from 'react'
import { ArrowUpRight } from 'lucide-react'
import type { Dict, Locale } from '@/content/types'
import { author, github, linkedin, localePath, otherLocale, thesisPdf } from '@/lib/i18n'

type NavProps = {
  locale: Locale
  dict: Dict
  path: '/' | '/project' | '/system'
  /** Chapter anchors to track on the project page. */
  chapters?: { id: string; label: string }[]
}

export function SiteNav({ locale, dict, path, chapters }: NavProps) {
  const [active, setActive] = useState<string | null>(null)
  const [scrolled, setScrolled] = useState(false)

  useEffect(() => {
    document.documentElement.lang = locale === 'pt' ? 'pt-BR' : 'en'
  }, [locale])

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 40)
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  useEffect(() => {
    if (!chapters?.length) return
    const sections = chapters.map((c) => document.getElementById(c.id)).filter(Boolean) as HTMLElement[]
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.filter((e) => e.isIntersecting).sort((a, b) => b.intersectionRatio - a.intersectionRatio)
        if (visible[0]) setActive(visible[0].target.id)
      },
      { rootMargin: '-30% 0px -60% 0px', threshold: [0, 0.1, 0.25] },
    )
    sections.forEach((s) => observer.observe(s))
    return () => observer.disconnect()
  }, [chapters])

  const other = otherLocale(locale)

  return (
    <header className={`nav ${scrolled ? 'is-scrolled' : ''}`}>
      <Link className="wordmark" href={localePath(locale, '/')} aria-label={dict.nav.home}>
        <span className="wordmark-mark" aria-hidden="true" />
        <span>Deforestation<br />Predictor</span>
      </Link>
      {chapters?.length ? (
        <nav className="nav-chapters" aria-label="Chapters">
          {chapters.map((c, i) => (
            <a key={c.id} href={`#${c.id}`} className={active === c.id ? 'is-active' : ''}>
              <span className="mono">{String(i + 1).padStart(2, '0')}</span>{c.label}
            </a>
          ))}
        </nav>
      ) : null}
      <nav className="nav-links" aria-label="Main">
        <Link href={localePath(locale, '/project')} className={path === '/project' ? 'is-current' : ''}>{dict.nav.project}</Link>
        <Link href={localePath(locale, '/system')} className={path === '/system' ? 'is-current' : ''}>{dict.nav.system}</Link>
        <a href={github} target="_blank" rel="noreferrer" className="nav-ext">{dict.nav.github} <ArrowUpRight size={13} /></a>
        <Link href={localePath(other, path)} className="nav-lang" lang={other} hrefLang={other} aria-label={other === 'pt' ? 'Português' : 'English'}>
          {dict.nav.switchTo}
        </Link>
      </nav>
      {locale === 'pt' && <PtNotice />}
    </header>
  )
}

function PtNotice() {
  const [open, setOpen] = useState(true)
  useEffect(() => { if (sessionStorage.getItem('pt-notice') === 'off') setOpen(false) }, [])
  if (!open) return null
  return (
    <aside className="pt-notice" role="note">
      <span>Esta parte foi redigida por IA, porque a tese foi escrita em inglês. Perdão pelo português ruim: ele ainda está sendo corrigido pela humana.</span>
      <button type="button" aria-label="Fechar" onClick={() => { sessionStorage.setItem('pt-notice', 'off'); setOpen(false) }}>×</button>
    </aside>
  )
}

export function Footer({ locale, dict }: { locale: Locale; dict: Dict }) {
  return (
    <footer className="footer">
      <div className="footer-main">
        <span className="footer-by">{dict.footer.by}</span>
        <strong>{author}</strong>
      </div>
      <nav className="footer-links" aria-label="Links">
        <a href={github} target="_blank" rel="noreferrer">{dict.footer.code} <ArrowUpRight size={13} /></a>
        <a href={thesisPdf} target="_blank" rel="noreferrer">{dict.footer.thesis} <ArrowUpRight size={13} /></a>
        {linkedin && <a href={linkedin} target="_blank" rel="noreferrer">{dict.footer.linkedin} <ArrowUpRight size={13} /></a>}
        <Link href={localePath(otherLocale(locale), '/')}>{locale === 'en' ? 'Versão em português' : 'English version'}</Link>
      </nav>
      <p className="footer-data">{dict.footer.data}</p>
    </footer>
  )
}
