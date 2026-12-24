'use client'

import { useState } from 'react'
import { Figure } from './figure'
import { SplitControl } from './split-control'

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
        <SplitControl value={split} onChange={setSplit} label={ariaLabel} />
        <span className="compare-handle" aria-hidden="true" style={{ left: `${split}%` }}><span /></span>
      </div>
      {caption && <p className="compare-caption">{caption}</p>}
    </div>
  )
}
