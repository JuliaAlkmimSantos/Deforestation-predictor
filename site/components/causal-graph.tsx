'use client'

import { useState } from 'react'
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion'
import { X } from 'lucide-react'
import type { Dict } from '@/content/types'
import { Figure } from './figure'

const POSITIONS: Record<string, { x: number; y: number }> = {
  pasture: { x: 180, y: 126 },
  roads: { x: 180, y: 292 },
  mining: { x: 180, y: 460 },
  fire: { x: 500, y: 126 },
  clearing: { x: 500, y: 322 },
  territories: { x: 830, y: 322 },
}
const CURVES: Record<string, number> = {
  'pasture-clearing': 18, 'roads-pasture': -18, 'roads-mining': 18, 'roads-clearing': -8,
  'mining-clearing': -18, 'fire-pasture': -16, 'pasture-fire': 20, 'clearing-territories': -24,
}
const IMAGES: Record<string, string> = {
  pasture: '/story/problem-2-pasture.png',
  roads: '/story/problem-3-roads.png',
  mining: '/story/problem-4-mining.png',
  fire: '/story/problem-5-fire.png',
  clearing: '/story/observed-2023/aoi1.png',
  territories: '/story/data-aoi-overview.png',
}

export function CausalGraph({ t }: { t: Dict['ui']['graph'] }) {
  const [hovered, setHovered] = useState<string | null>(null)
  const [selected, setSelected] = useState<string | null>(null)
  const reduced = useReducedMotion()
  const node = (id: string) => t.nodes.find((n) => n.id === id)!
  const half = (id: string) => (id === 'territories' ? 116 : 72)

  const pathFor = (from: string, to: string) => {
    const a = POSITIONS[from]
    const b = POSITIONS[to]
    const curve = CURVES[`${from}-${to}`] ?? 0
    return { d: `M ${a.x + half(from)} ${a.y} Q ${(a.x + b.x) / 2} ${(a.y + b.y) / 2 + curve} ${b.x - half(to)} ${b.y}`, lx: (a.x + b.x) / 2, ly: (a.y + b.y) / 2 + curve - 8 }
  }

  const sel = selected ? node(selected) : null

  return (
    <section className="graph" aria-label={t.eyebrow}>
      <div className="graph-canvas" onMouseLeave={() => setHovered(null)}>
        <svg viewBox="0 0 1000 590" role="img" aria-label={t.eyebrow}>
          <defs>
            <marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L6,3 z" /></marker>
          </defs>
          {t.edges.map((edge) => {
            const { d, lx, ly } = pathFor(edge.from, edge.to)
            const focus = hovered === edge.from || hovered === edge.to
            const dim = hovered && !focus
            return (
              <g key={`${edge.from}-${edge.to}`} className={`graph-edge ${dim ? 'is-dim' : ''} ${focus ? 'is-focus' : ''}`}>
                <path d={d} markerEnd="url(#arrow)" strokeDasharray={edge.from === 'pasture' && edge.to === 'fire' ? '7 5' : undefined} />
                <text x={lx} y={ly}>{edge.label}</text>
              </g>
            )
          })}
          {t.nodes.map((n) => {
            const p = POSITIONS[n.id]
            const dim = hovered && hovered !== n.id
            return (
              <g
                key={n.id}
                className={`graph-node ${dim ? 'is-dim' : ''} ${n.id === 'clearing' ? 'is-core' : ''} ${n.id === 'territories' ? 'is-end' : ''}`}
                role="button"
                tabIndex={0}
                aria-label={n.label}
                onMouseEnter={() => setHovered(n.id)}
                onFocus={() => setHovered(n.id)}
                onBlur={() => setHovered(null)}
                onClick={() => setSelected(n.id)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault()
                    setSelected(n.id)
                  }
                }}
              >
                <rect x={p.x - half(n.id)} y={p.y - 27} width={half(n.id) * 2} height="54" rx="27" />
                <text x={p.x} y={p.y + 5}>{n.label}</text>
              </g>
            )
          })}
        </svg>
      </div>
      <p className="graph-hint">{t.hint}</p>
      <AnimatePresence>
        {sel && (
          <motion.div className="drawer-backdrop" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onMouseDown={(e) => { if (e.target === e.currentTarget) setSelected(null) }}>
            <motion.aside className="drawer" role="dialog" aria-modal="true" aria-labelledby="graph-drawer-title" initial={reduced ? false : { x: 30, opacity: 0 }} animate={{ x: 0, opacity: 1 }} exit={reduced ? { opacity: 0 } : { x: 30, opacity: 0 }}>
              <button className="drawer-close" onClick={() => setSelected(null)} aria-label={t.close}><X size={18} /></button>
              <span className="eyebrow">{t.eyebrow}</span>
              <h3 id="graph-drawer-title">{sel.label}</h3>
              <dl className="drawer-facts">{sel.facts.map((f) => (<div key={f.h}><dt>{f.h}</dt><dd>{f.text}</dd></div>))}</dl>
              <Figure src={IMAGES[sel.id]} alt={sel.label} ratio={sel.id === 'territories' ? '16/9' : '4/5'} />
            </motion.aside>
          </motion.div>
        )}
      </AnimatePresence>
    </section>
  )
}
