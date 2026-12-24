'use client'

import { useEffect, useRef, useState, type ReactNode } from 'react'

export type StoryStep = {
  id?: string
  kicker?: string
  title: string
  text: ReactNode
  /** Visual shown in the sticky panel while this step is in view (ignored when `render` is given). */
  visual?: ReactNode
  /** Optional caption shown under the visual. */
  caption?: string
}

type Props = {
  steps: StoryStep[]
  label: string
  /** Render one shared visual from the active index instead of one visual per step. */
  render?: (active: number) => ReactNode
  /** Light or dark surface; controls text colours through CSS. */
  tone?: 'dark' | 'light'
  className?: string
}

/**
 * Scrollytelling block: the text steps scroll on one side while the visual column stays pinned.
 * The step nearest the middle of the viewport becomes active and its visual fades in.
 * All visuals stay mounted, so interactive ones keep their state while the reader scrolls.
 */
export function ScrollStory({ steps, label, render, tone = 'dark', className = '' }: Props) {
  const [active, setActive] = useState(0)
  const refs = useRef<(HTMLElement | null)[]>([])

  useEffect(() => {
    const nodes = refs.current.filter(Boolean) as HTMLElement[]
    if (!nodes.length || typeof IntersectionObserver === 'undefined') return
    const ratios = new Map<Element, number>()
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) ratios.set(entry.target, entry.isIntersecting ? entry.intersectionRatio : 0)
        let best = -1
        let bestRatio = 0
        nodes.forEach((node, index) => {
          const ratio = ratios.get(node) ?? 0
          if (ratio > bestRatio) {
            bestRatio = ratio
            best = index
          }
        })
        if (best >= 0) setActive(best)
      },
      { rootMargin: '-35% 0px -35% 0px', threshold: [0, 0.2, 0.4, 0.6, 0.8, 1] },
    )
    nodes.forEach((node) => observer.observe(node))
    return () => observer.disconnect()
  }, [steps.length])

  const current = steps[active]

  return (
    <div className={`story story-${tone} ${className}`} aria-label={label}>
      <div className="story-visual" aria-live="polite">
        <div className="story-visual-stack">
          {render ? <div className="story-visual-item is-active">{render(active)}</div> : steps.map((step, index) => (
            <div
              key={step.id ?? index}
              className={`story-visual-item ${index === active ? 'is-active' : ''}`}
              aria-hidden={index !== active}
            >
              {step.visual}
            </div>
          ))}
        </div>
        <div className="story-visual-meta">
          <span className="story-caption">{current?.caption}</span>
          <span className="story-counter mono">
            {String(active + 1).padStart(2, '0')} / {String(steps.length).padStart(2, '0')}
          </span>
        </div>
      </div>
      <div className="story-steps">
        {steps.map((step, index) => (
          <article
            key={step.id ?? index}
            id={step.id}
            ref={(node) => {
              refs.current[index] = node
            }}
            className={`story-step ${index === active ? 'is-active' : ''}`}
          >
            {step.kicker && <span className="eyebrow">{step.kicker}</span>}
            <h3>{step.title}</h3>
            <div className="story-text">{typeof step.text === 'string' ? <p>{step.text}</p> : step.text}</div>
          </article>
        ))}
      </div>
    </div>
  )
}
