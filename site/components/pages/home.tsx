import Link from 'next/link'
import { ArrowDown, ArrowUpRight, MoveRight } from 'lucide-react'
import type { Locale } from '@/content/types'
import { author, getDict, localePath } from '@/lib/i18n'
import { Figure } from '@/components/figure'
import { Footer, SiteNav } from '@/components/site'

export function HomePage({ locale }: { locale: Locale }) {
  const d = getDict(locale)
  const project = localePath(locale, '/project')
  return (
    <main className="page">
      <SiteNav locale={locale} dict={d} path="/" />
      <section className="hero">
        <img className="hero-image" src="/story/hero-aoi1-satellite.png" alt="" />
        <div className="hero-shade" />
        <div className="hero-copy">
          <span className="eyebrow">{d.home.eyebrow}</span>
          <h1>{d.home.title} <em>{d.home.titleEm}</em></h1>
          <p>{d.home.lede}</p>
          <span className="hero-author">{d.footer.by} {author}</span>
          <a href="#doors" className="link-arrow">{d.home.explore} <ArrowDown size={16} /></a>
        </div>
        <span className="hero-coord mono">AOI1 · 02° 41′ S · 51° 46′ W<br />AOI2 · 06° 13′ S · 50° 34′ W</span>
      </section>

      <section className="doors" id="doors">
        <header className="doors-head">
          <span className="eyebrow">{d.home.doorsEyebrow}</span>
          <h2>{d.home.doorsTitle}</h2>
        </header>
        <Link href={project} className="door">
          <Figure src="/story/problem-3-roads.png" alt={d.home.doorProject.caption} ratio="4/3" />
          <span className="door-title">{d.home.doorProject.title} <ArrowUpRight size={20} /></span>
          <p>{d.home.doorProject.text}</p>
        </Link>
        <Link href={localePath(locale, '/system')} className="door">
          <Figure src="/figures/fig_pipeline_flowchart.png" alt={d.home.doorSystem.caption} ratio="4/3" fit="contain" className="figure-paper" />
          <span className="door-title">{d.home.doorSystem.title} <ArrowUpRight size={20} /></span>
          <p>{d.home.doorSystem.text}</p>
        </Link>
      </section>

      <p className="stat-band">
        <strong>{d.home.band.stat1}</strong> <strong>{d.home.band.stat2}</strong> <span>{d.home.band.text}</span>
        <Link href={`${project}#results`}>{d.home.band.link} <MoveRight size={16} /></Link>
      </p>

      <section className="question">
        <span className="eyebrow">{d.home.question.eyebrow}</span>
        <p>{d.home.question.text}</p>
        <Link href={`${project}#results`} className="link-arrow">{d.home.question.link} <MoveRight size={16} /></Link>
      </section>
      <Footer locale={locale} dict={d} />
    </main>
  )
}
