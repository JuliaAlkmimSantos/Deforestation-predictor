'use client'

import { useState } from 'react'
import type { Dict } from '@/content/types'
import { Figure } from './figure'

/** Four distance bands, one per variable, switchable. */
export function BandSelector({ t }: { t: Dict['ui']['bands'] }) {
  const bands = [
    { id: 'deforestation', year: '2000' },
    { id: 'pasture', year: '2000' },
    { id: 'mining', year: '2000' },
    { id: 'roads', year: '2011' },
  ]
  const [active, setActive] = useState(0)
  const band = bands[active]
  return (
    <div className="band-selector">
      <div className="band-tabs" role="group" aria-label={t.choose}>
        {bands.map((b, i) => (
          <button key={b.id} type="button" aria-pressed={active === i} onClick={() => setActive(i)}>
            <span>{t.items[i]}</span><small className="mono">{b.year}</small>
          </button>
        ))}
      </div>
      <Figure src={`/figures/fig_band_${band.id}_${band.year}.png`} alt={`${t.items[active]} · ${band.year}`} caption={`${t.items[active]} · ${band.year}. ${t.caption}`} ratio="408/367" />
    </div>
  )
}

/** The four variables stacked as layers of one input image. */
export function BandStack() {
  const layers = ['fig_band_roads_2011', 'fig_band_mining_2000', 'fig_band_pasture_2000', 'fig_band_deforestation_2000']
  return (
    <div className="band-stack" aria-hidden="true">
      {layers.map((name, i) => (
        <img key={name} src={`/figures/${name}.png`} alt="" style={{ '--i': i } as React.CSSProperties} />
      ))}
      <span className="band-stack-label mono">× 22</span>
    </div>
  )
}

/** One grid cell and the 35 × 35 patch cropped around it, with band depth suggested behind. */
export function PatchDiagram({ t }: { t: Dict['ui']['patch'] }) {
  const cells = 7
  const size = 320
  const cell = size / cells
  return (
    <figure className="patch-diagram">
      <svg viewBox="-40 -40 500 420" role="img" aria-label={t.title}>
        {/* band depth */}
        {[3, 2, 1].map((k) => (
          <rect key={k} x={cell * 2 - 10 + k * 7} y={cell * 2 - 10 - k * 7} width={cell * 3 + 20} height={cell * 3 + 20} className="patch-depth" />
        ))}
        {/* grid */}
        {Array.from({ length: cells + 1 }, (_, i) => (
          <g key={i}>
            <line x1={0} y1={i * cell} x2={size} y2={i * cell} className="patch-grid" />
            <line x1={i * cell} y1={0} x2={i * cell} y2={size} className="patch-grid" />
          </g>
        ))}
        {/* the cell */}
        <rect x={cell * 3} y={cell * 3} width={cell} height={cell} className="patch-cell" />
        {/* the patch */}
        <rect x={cell * 2 - 10} y={cell * 2 - 10} width={cell * 3 + 20} height={cell * 3 + 20} className="patch-box" />
        <text x={cell * 3.5} y={cell * 3.5 + 4} className="patch-text">1</text>
        <text x={cell * 2 - 10} y={cell * 2 - 18} className="patch-label">{t.patch}</text>
        <text x={size} y={size + 22} textAnchor="end" className="patch-label">{t.cell}</text>
        <text x={cell * 5 + 32} y={cell * 2 - 26} className="patch-label patch-label-depth">{t.bands}</text>
      </svg>
      <figcaption>{t.title}</figcaption>
    </figure>
  )
}

/** Deterministic 80/20 assignment of 20 km blocks over a 150 km square. */
export function BlockSplit({ t }: { t: Dict['ui']['blocks'] }) {
  const n = 8
  const test = new Set([2, 5, 11, 20, 25, 30, 36, 41, 47, 50, 58, 61, 63])
  const block = 40
  return (
    <figure className="block-split">
      <svg viewBox={`0 0 ${n * block} ${n * block}`} role="img" aria-label={t.caption}>
        {Array.from({ length: n * n }, (_, i) => {
          const x = (i % n) * block
          const y = Math.floor(i / n) * block
          return <rect key={i} x={x} y={y} width={block} height={block} className={test.has(i) ? 'block-test' : 'block-train'} />
        })}
        {Array.from({ length: n * 7 + 1 }, (_, i) => (
          <g key={i}>
            <line x1={0} y1={(i * block) / 7} x2={n * block} y2={(i * block) / 7} className="block-cellgrid" />
            <line x1={(i * block) / 7} y1={0} x2={(i * block) / 7} y2={n * block} className="block-cellgrid" />
          </g>
        ))}
        {Array.from({ length: n + 1 }, (_, i) => (
          <g key={`b${i}`}>
            <line x1={0} y1={i * block} x2={n * block} y2={i * block} className="block-grid" />
            <line x1={i * block} y1={0} x2={i * block} y2={n * block} className="block-grid" />
          </g>
        ))}
      </svg>
      <figcaption>
        <span><i className="swatch swatch-train" />{t.train}</span>
        <span><i className="swatch swatch-test" />{t.test}</span>
        <small>{t.caption}</small>
      </figcaption>
    </figure>
  )
}

export function ArchitectureFlow({ boxes }: { boxes: string[] }) {
  return (
    <ol className="arch-flow">
      {boxes.map((b) => <li key={b}>{b}</li>)}
    </ol>
  )
}
