'use client'

import { useState } from 'react'
import { Figure } from './figure'

type Props = {
  before: string
  after: string
  beforeLabel: string
  afterLabel: string
  alt: string
  ratio?: string
  caption?: string
  ariaLabel: string
}

/** Before/after slider over two images of the same extent. */
export function ImageCompare({ before, after, beforeLabel, afterLabel, alt, ratio = '1024/913', caption, ariaLabel }: Props) {
  const [split, setSplit] = useState(50)
  return (
    <div className="compare">
      <div className="compare-stage" style={{ aspectRatio: ratio }}>
        <Figure src={before} alt={`${alt} · ${beforeLabel}`} ratio={ratio} className="compare-base" />
        <div className="compare-after" style={{ clipPath: `inset(0 0 0 ${split}%)` }}>
          <Figure src={after} alt={`${alt} · ${afterLabel}`} ratio={ratio} />
        </div>
        <span className="cellmap-badge left">{beforeLabel}</span>
        <span className="cellmap-badge right">{afterLabel}</span>
        <input
          className="cellmap-split"
          type="range"
          min={0}
          max={100}
          value={split}
          aria-label={ariaLabel}
          onChange={(event) => setSplit(Number(event.target.value))}
        />
        <span className="compare-handle" aria-hidden="true" style={{ left: `${split}%` }}><span /></span>
      </div>
      {caption && <p className="compare-caption">{caption}</p>}
    </div>
  )
}
