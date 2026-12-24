'use client'

import { useEffect, useMemo, useState } from 'react'

export type CellRow = [col: number, row: number, prob: number, pred: number, label: number, prev: number]
export type CellData = {
  aoi: number
  model: string
  year: number
  threshold: number
  grid: { cols: number; rows: number; lon0: number; lat0: number; dlon: number; dlat: number }
  counts: Record<Outcome, number>
  cells: CellRow[]
}

export type Outcome =
  | 'persistent_predicted'
  | 'new_caught'
  | 'new_missed'
  | 'persistent_missed'
  | 'false_positive'
  | 'true_negative'

/** Thesis map legend. These are data colours, kept as in the thesis figures. */
export const OUTCOME_COLOURS: Record<Outcome, string> = {
  persistent_predicted: '#F2D23B',
  false_positive: '#8C5A2B',
  new_missed: '#D1332B',
  new_caught: '#3CCB4A',
  true_negative: '#0B0B0B',
  persistent_missed: '#F4EFE6',
}

export const OUTCOME_ORDER: Outcome[] = ['persistent_predicted', 'new_caught', 'new_missed', 'persistent_missed', 'false_positive', 'true_negative']

// Site colours for the observed / predicted layers.
const FOREST = '#0F3B2E'
const UMBER = '#4E3426'
const TERRACOTTA = '#D2743F'
const BROWN = '#8C4A2B'

export type CellMapLabels = {
  area: string
  model: string
  observed: string
  predicted: string
  compare: string
  evaluate: string
  outcomes: Record<Outcome, string>
  layers: { forest: string; cleared: string; newClearing: string; predictedNew: string; predictedPersistent: string }
  probability: string
  threshold: string
  cells: string
  loading: string
  hint: string
}

type Props = {
  labels: CellMapLabels
  defaultAoi?: 1 | 2
  defaultModel?: 'cnn' | 'lstm'
  /** compare: observed vs predicted slider; evaluate: six-class thesis map; labels: observed only. */
  mode?: 'compare' | 'evaluate' | 'labels'
  lockControls?: boolean
  showModeSwitch?: boolean
  /** Pre-highlight one outcome class (used by the Results story). */
  highlight?: Outcome | null
}

export function outcomeOf(cell: CellRow): Outcome {
  const [, , , pred, label, prev] = cell
  if (label === 1 && pred === 1) return prev === 1 ? 'persistent_predicted' : 'new_caught'
  if (label === 1 && pred === 0) return prev === 1 ? 'persistent_missed' : 'new_missed'
  if (label === 0 && pred === 1) return 'false_positive'
  return 'true_negative'
}

function observedColour(cell: CellRow) {
  const [, , , , label, prev] = cell
  if (label === 1 && prev === 0) return TERRACOTTA
  if (label === 1) return UMBER
  return FOREST
}

function predictedColour(cell: CellRow) {
  const [, , , pred, , prev] = cell
  if (pred === 1 && prev === 0) return TERRACOTTA
  if (pred === 1) return BROWN
  return FOREST
}

const cache = new Map<string, Promise<CellData>>()
export function loadCells(aoi: number, model: string) {
  const key = `${aoi}-${model}`
  if (!cache.has(key)) {
    cache.set(key, fetch(`/data/cells_aoi${aoi}_${model}.json`).then((r) => r.json() as Promise<CellData>))
  }
  return cache.get(key)!
}

/** Interactive 3 x 3 km cell map drawn from the thesis prediction exports. */
export function CellMap({
  labels,
  defaultAoi = 1,
  defaultModel = 'lstm',
  mode: initialMode = 'compare',
  lockControls = false,
  showModeSwitch = true,
  highlight = null,
}: Props) {
  const [aoi, setAoi] = useState<1 | 2>(defaultAoi)
  const [model, setModel] = useState<'cnn' | 'lstm'>(defaultModel)
  const [mode, setMode] = useState(initialMode)
  const [data, setData] = useState<CellData | null>(null)
  const [split, setSplit] = useState(50)
  const [focus, setFocus] = useState<Outcome | null>(highlight)
  const [hover, setHover] = useState<CellRow | null>(null)

  useEffect(() => setFocus(highlight), [highlight])
  useEffect(() => setAoi(defaultAoi), [defaultAoi])
  useEffect(() => setModel(defaultModel), [defaultModel])
  useEffect(() => setMode(initialMode), [initialMode])
  useEffect(() => {
    let alive = true
    loadCells(aoi, model).then((d) => alive && setData(d))
    return () => {
      alive = false
    }
  }, [aoi, model])

  const outcomes = useMemo(() => (data ? data.cells.map(outcomeOf) : []), [data])

  if (!data) return <div className="cellmap cellmap-loading">{labels.loading}</div>

  const { cols, rows } = data.grid
  const total = data.cells.length
  const gap = 0.08

  const rect = (cell: CellRow, fill: string, opacity = 1) => (
    <rect
      key={`${cell[0]}-${cell[1]}`}
      x={cell[0] + gap / 2}
      y={cell[1] + gap / 2}
      width={1 - gap}
      height={1 - gap}
      fill={fill}
      opacity={opacity}
      onMouseEnter={() => setHover(cell)}
      onMouseLeave={() => setHover(null)}
    />
  )

  const probability = hover ? hover[2] : null
  const hoverOutcome = hover ? outcomeOf(hover) : null

  return (
    <div className={`cellmap cellmap-${mode}`}>
      {!lockControls && (
        <div className="cellmap-controls">
          <div className="segmented" role="group" aria-label={labels.area}>
            {([1, 2] as const).map((n) => (
              <button key={n} type="button" aria-pressed={aoi === n} onClick={() => setAoi(n)}>AOI{n}</button>
            ))}
          </div>
          {mode !== 'labels' && (
            <div className="segmented" role="group" aria-label={labels.model}>
              <button type="button" aria-pressed={model === 'cnn'} onClick={() => setModel('cnn')}>CNN</button>
              <button type="button" aria-pressed={model === 'lstm'} onClick={() => setModel('lstm')}>CNN-LSTM</button>
            </div>
          )}
          {showModeSwitch && mode !== 'labels' && (
            <div className="segmented" role="group" aria-label="View">
              <button type="button" aria-pressed={mode === 'compare'} onClick={() => setMode('compare')}>{labels.compare}</button>
              <button type="button" aria-pressed={mode === 'evaluate'} onClick={() => setMode('evaluate')}>{labels.evaluate}</button>
            </div>
          )}
        </div>
      )}

      <div className="cellmap-stage" style={{ aspectRatio: `${cols} / ${rows}` }}>
        {mode === 'evaluate' && (
          <svg viewBox={`0 0 ${cols} ${rows}`} className="cellmap-layer" shapeRendering="crispEdges">
            {data.cells.map((cell, i) => rect(cell, OUTCOME_COLOURS[outcomes[i]], focus && outcomes[i] !== focus ? 0.12 : 1))}
          </svg>
        )}
        {mode === 'labels' && (
          <svg viewBox={`0 0 ${cols} ${rows}`} className="cellmap-layer" shapeRendering="crispEdges">
            {data.cells.map((cell) => rect(cell, observedColour(cell)))}
          </svg>
        )}
        {mode === 'compare' && (
          <>
            <svg viewBox={`0 0 ${cols} ${rows}`} className="cellmap-layer" shapeRendering="crispEdges">
              {data.cells.map((cell) => rect(cell, observedColour(cell)))}
            </svg>
            <svg
              viewBox={`0 0 ${cols} ${rows}`}
              className="cellmap-layer cellmap-after"
              shapeRendering="crispEdges"
              style={{ clipPath: `inset(0 0 0 ${split}%)` }}
            >
              {data.cells.map((cell) => rect(cell, predictedColour(cell)))}
            </svg>
            <span className="cellmap-badge left">{labels.observed} {data.year}</span>
            <span className="cellmap-badge right">{labels.predicted} · {model === 'cnn' ? 'CNN' : 'CNN-LSTM'}</span>
            <input
              className="cellmap-split"
              type="range"
              min={0}
              max={100}
              value={split}
              aria-label={labels.compare}
              onChange={(event) => setSplit(Number(event.target.value))}
            />
            <span className="compare-handle" aria-hidden="true" style={{ left: `${split}%` }}><span /></span>
          </>
        )}
        {hover && (
          <div className="cellmap-tip mono">
            <b>{labels.probability}: {probability?.toFixed(3)}</b>
            <span>{hoverOutcome && labels.outcomes[hoverOutcome]}</span>
          </div>
        )}
      </div>

      {mode === 'evaluate' ? (
        <ul className="legend-grid" aria-label="Legend">
          {OUTCOME_ORDER.map((key) => (
            <li key={key}>
              <button
                type="button"
                aria-pressed={focus === key}
                onMouseEnter={() => setFocus(key)}
                onMouseLeave={() => setFocus(highlight)}
                onClick={() => setFocus(focus === key ? null : key)}
              >
                <i style={{ background: OUTCOME_COLOURS[key] }} />
                <span>{labels.outcomes[key]}</span>
                <b className="mono">{data.counts[key]}</b>
              </button>
            </li>
          ))}
        </ul>
      ) : (
        <ul className="legend-row" aria-label="Legend">
          <li><i style={{ background: FOREST }} />{labels.layers.forest}</li>
          <li><i style={{ background: UMBER }} />{labels.layers.cleared}</li>
          <li><i style={{ background: TERRACOTTA }} />{mode === 'compare' ? `${labels.layers.newClearing} / ${labels.layers.predictedNew}` : labels.layers.newClearing}</li>
          {mode === 'compare' && <li><i style={{ background: BROWN }} />{labels.layers.predictedPersistent}</li>}
        </ul>
      )}
      <p className="cellmap-foot mono">
        AOI{data.aoi} · {model === 'cnn' ? 'CNN' : 'CNN-LSTM'} · {labels.threshold} {data.threshold} · {total.toLocaleString()} {labels.cells}
        {mode !== 'labels' && <> · {labels.hint}</>}
      </p>
    </div>
  )
}
