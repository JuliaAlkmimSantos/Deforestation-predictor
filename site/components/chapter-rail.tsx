'use client'

import { useEffect, useState } from 'react'

type Chapter = { id: string; label: string }

/**
 * Fixed chapter rail (desktop). One marker per chapter; the active marker's
 * track fills as the reader moves through that chapter, and the label slides
 * in beside it. Chapter starts are the cover anchors; the last chapter ends at
 * the element matching `endSelector`.
 */
export function ChapterRail({ chapters, endSelector = '.closing' }: { chapters: Chapter[]; endSelector?: string }) {
  const [active, setActive] = useState(-1)
  const [progress, setProgress] = useState(0)
  // true for a moment after the active chapter changes: shows the label beside the dot
  const [fresh, setFresh] = useState(false)

  useEffect(() => {
    let raf = 0
    const measure = () => {
      raf = 0
      const line = window.scrollY + window.innerHeight * 0.4
      const tops = chapters.map((c) => {
        const el = document.getElementById(c.id)
        return el ? el.getBoundingClientRect().top + window.scrollY : Infinity
      })
      const endEl = document.querySelector(endSelector)
      const end = endEl ? endEl.getBoundingClientRect().top + window.scrollY : document.body.scrollHeight
      let i = -1
      tops.forEach((t, k) => { if (line >= t) i = k })
      if (i < 0) { setActive(-1); setProgress(0); return }
      const start = tops[i]
      const stop = i + 1 < tops.length ? tops[i + 1] : end
      const p = Math.min(1, Math.max(0, (line - start) / Math.max(1, stop - start)))
      setActive(i)
      setProgress(p)
    }
    const onScroll = () => { if (!raf) raf = requestAnimationFrame(measure) }
    measure()
    window.addEventListener('scroll', onScroll, { passive: true })
    window.addEventListener('resize', onScroll)
    return () => {
      window.removeEventListener('scroll', onScroll)
      window.removeEventListener('resize', onScroll)
      if (raf) cancelAnimationFrame(raf)
    }
  }, [chapters, endSelector])

  useEffect(() => {
    if (active < 0) return
    setFresh(true)
    const t = setTimeout(() => setFresh(false), 2600)
    return () => clearTimeout(t)
  }, [active])

  return (
    <nav className={`rail ${active >= 0 ? 'is-on' : ''} ${fresh ? 'is-fresh' : ''}`} aria-label="Chapters">
      <ol>
        {chapters.map((c, i) => {
          const state = i < active ? 'is-done' : i === active ? 'is-active' : ''
          return (
            <li key={c.id} className={`rail-item ${state}`} style={{ '--p': i < active ? 1 : i === active ? progress : 0 } as React.CSSProperties}>
              <a href={`#${c.id}`} aria-current={i === active ? 'step' : undefined}>
                <span className="rail-track"><span className="rail-fill" /></span>
                {/* key restarts the pop animation each time the active chapter changes */}
                <span className="rail-dot" key={i === active ? `on-${i}` : `off-${i}`} />
                <span className="rail-label">
                  <span className="mono">{String(i + 1).padStart(2, '0')}</span>
                  {c.label}
                </span>
              </a>
            </li>
          )
        })}
      </ol>
    </nav>
  )
}
