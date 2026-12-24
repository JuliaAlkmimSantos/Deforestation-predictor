'use client'

import { useEffect, useState } from 'react'
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion'
import {
  loadCells,
  outcomeOf,
  OUTCOME_COLOURS,
  OUTCOME_ORDER,
  type CellData,
  type CellMapLabels,
  type CellRow,
  type Outcome,
} from './cell-map'

type Model = 'cnn' | 'lstm'

type Props = {
  labels: CellMapLabels
  aoi: 1 | 2
  /** Which model maps to show, left to right. */
  models?: Model[]
  /** Outcome class isolated on every map (null shows all six). */
  highlight?: Outcome | null
}

const MODEL_NAME: Record<Model, string> = { cnn: 'CNN', lstm: 'CNN-LSTM' }

/**
 * One or more six-outcome maps of the same area, each under a colour-coded
 * model header (green CNN, terracotta CNN-LSTM). The same class is isolated on
 * every map. Changing `aoi` slides the maps out and the other area's in.
 */
export function CellMapPair({ labels, aoi, models = ['lstm'], highlight = null }: Props) {
  const key = `${aoi}:${models.join('+')}`
  const [sets, setSets] = useState<Record<string, CellData[]>>({})
  const [focus, setFocus] = useState<Outcome | null>(highlight)
  const [hover, setHover] = useState<{ model: Model; cell: CellRow } | null>(null)
  const reduced = useReducedMotion()

  useEffect(() => setFocus(highlight), [highlight])

  useEffect(() => {
    let alive = true
    Promise.all(models.map((m) => loadCells(aoi, m))).then((d) => {
      if (alive) setSets((prev) => ({ ...prev, [key]: d }))
    })
    // warm the other area so the slide is instant
    const other = aoi === 1 ? 2 : 1
    models.forEach((m) => loadCells(other, m))
    return () => {
      alive = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])

  const data = sets[key]
  const gap = 0.08

  return (
    <div className={`pair pair-n${models.length}`}>
      <div className="pair-head">
        <span className="pair-area">AOI{aoi}</span>
        <span className="pair-focus">{focus ? labels.outcomes[focus] : labels.evaluate}</span>
      </div>

      <div className="pair-stage">
        <AnimatePresence mode="wait" initial={false}>
          <motion.div
            key={key}
            className="pair-maps"
            style={{ gridTemplateColumns: `repeat(${models.length}, minmax(0, 1fr))` }}
            initial={reduced ? { opacity: 0 } : { x: '45%', opacity: 0 }}
            animate={{ x: 0, opacity: 1 }}
            exit={reduced ? { opacity: 0 } : { x: '-45%', opacity: 0 }}
            transition={{ duration: 0.45, ease: [0.2, 0.8, 0.2, 1] }}
          >
            {data
              ? models.map((model, i) => {
                  const d = data[i]
                  const { cols, rows } = d.grid
                  return (
                    <figure key={model} className={`pair-map pair-${model}`}>
                      <figcaption className="pair-label">
                        <b>{MODEL_NAME[model]}</b>
                        <span className="mono">{labels.threshold} {d.threshold}</span>
                      </figcaption>
                      <div className="cellmap-stage" style={{ aspectRatio: `${cols} / ${rows}` }}>
                        <svg viewBox={`0 0 ${cols} ${rows}`} className="cellmap-layer" shapeRendering="crispEdges">
                          {d.cells.map((cell) => {
                            const o = outcomeOf(cell)
                            return (
                              <rect
                                key={`${cell[0]}-${cell[1]}`}
                                x={cell[0] + gap / 2}
                                y={cell[1] + gap / 2}
                                width={1 - gap}
                                height={1 - gap}
                                fill={OUTCOME_COLOURS[o]}
                                opacity={focus && o !== focus ? 0.12 : 1}
                                onMouseEnter={() => setHover({ model, cell })}
                                onMouseLeave={() => setHover(null)}
                              />
                            )
                          })}
                        </svg>
                        {hover && hover.model === model && (
                          <div className="cellmap-tip mono">
                            <b>{labels.probability}: {hover.cell[2].toFixed(3)}</b>
                            <span>{labels.outcomes[outcomeOf(hover.cell)]}</span>
                          </div>
                        )}
                      </div>
                      <div className="pair-count">
                        <strong className="mono">{(focus ? d.counts[focus] : d.cells.length).toLocaleString()}</strong>
                        <span>{focus ? labels.outcomes[focus] : labels.cells}</span>
                      </div>
                    </figure>
                  )
                })
              : <div className="cellmap-loading">{labels.loading}</div>}
          </motion.div>
        </AnimatePresence>
      </div>

      <ul className="legend-grid pair-legend" aria-label="Legend">
        {OUTCOME_ORDER.map((k) => (
          <li key={k}>
            <button
              type="button"
              aria-pressed={focus === k}
              onMouseEnter={() => setFocus(k)}
              onMouseLeave={() => setFocus(highlight)}
              onClick={() => setFocus(focus === k ? null : k)}
            >
              <i style={{ background: OUTCOME_COLOURS[k] }} />
              <span>{labels.outcomes[k]}</span>
              {data && <b className="mono">{data.map((d) => d.counts[k]).join(' · ')}</b>}
            </button>
          </li>
        ))}
      </ul>
      <p className="cellmap-foot mono">{models.map((m) => MODEL_NAME[m]).join(' · ')} · {labels.hint}</p>
    </div>
  )
}
