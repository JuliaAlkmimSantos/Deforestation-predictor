'use client'

import { useState } from 'react'
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion'
import { ArrowRight, ArrowUpRight, X } from 'lucide-react'
import type { Dict } from '@/content/types'
import { Figure } from './figure'

const IMAGES = ['/story/landcover/aoi1/2022.png', '/figures/fig_band_pasture_2000.png', '/figures/fig_arch_cnn_lstm.png', '/figures/fig_map_aoi1_lstm.png']

export function SystemPipeline({ nodes, t, close }: { nodes: Dict['system']['nodes']; t: Dict['system']['journey']; close: string }) {
  const [selected, setSelected] = useState<number | null>(null)
  const reduced = useReducedMotion()
  return (
    <>
      <ol className="pipeline">
        {nodes.map((node, i) => (
          <li key={node.title} className="pipeline-step">
            <button type="button" className="pipeline-node" onClick={() => setSelected(i)} aria-haspopup="dialog">
              <Figure src={IMAGES[i]} alt={node.title} ratio="4/3" fit={i === 2 ? 'cover' : 'cover'} />
              <span className="pipeline-index eyebrow">{t.labels[i]}</span>
              <strong>{node.title}</strong>
              <span className="pipeline-sub">{node.subtitle}</span>
              <span className="pipeline-open">{t.open} <ArrowUpRight size={14} /></span>
            </button>
            {i < nodes.length - 1 && <span className="pipeline-arrow" aria-hidden="true"><ArrowRight /></span>}
          </li>
        ))}
      </ol>
      <AnimatePresence>
        {selected !== null && (
          <motion.div className="drawer-backdrop" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onMouseDown={(e) => { if (e.target === e.currentTarget) setSelected(null) }}>
            <motion.aside className="drawer" role="dialog" aria-modal="true" aria-labelledby="pipeline-title" initial={reduced ? false : { x: 30, opacity: 0 }} animate={{ x: 0, opacity: 1 }} exit={reduced ? { opacity: 0 } : { x: 30, opacity: 0 }}>
              <button className="drawer-close" onClick={() => setSelected(null)} aria-label={close}><X size={18} /></button>
              <ol className="stage-bar" aria-hidden="true">
                {t.labels.map((l, i) => <li key={l} className={i === selected ? 'is-on' : i < selected ? 'is-done' : ''}><span />{l}</li>)}
              </ol>
              <span className="eyebrow">{t.step} {selected + 1} · {t.labels[selected]}</span>
              <h3 id="pipeline-title">{nodes[selected].title}</h3>
              <div className="stage">
                <p className="stage-role">{nodes[selected].role}</p>
                <dl>
                  <dt>{t.receives}</dt>
                  <dd>{nodes[selected].receives}{selected > 0 && <em> · {t.from} {t.labels[selected - 1]}</em>}</dd>
                  <dt>{t.inside}</dt>
                  <dd><ol>{nodes[selected].does.map((d) => <li key={d}>{d}</li>)}</ol></dd>
                  <dt>{t.handsOver}</dt>
                  <dd className="stage-out">{nodes[selected].hands}<em> · {selected < nodes.length - 1 ? `${t.to} ${t.labels[selected + 1]}` : `${t.to} ${t.labels[0]}`}</em></dd>
                </dl>
                <p className="stage-note">{nodes[selected].note}</p>
              </div>
              <div className="stage-nav">
                {selected > 0 ? <button type="button" onClick={() => setSelected(selected - 1)}>← {t.labels[selected - 1]}</button> : <span />}
                {selected < nodes.length - 1
                  ? <button type="button" onClick={() => setSelected(selected + 1)}>{t.labels[selected + 1]} →</button>
                  : <button type="button" onClick={() => setSelected(0)}>{t.backTo} {t.labels[0]} ↺</button>}
              </div>
            </motion.aside>
          </motion.div>
        )}
      </AnimatePresence>
    </>
  )
}
