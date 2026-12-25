import type { Dict } from '@/content/types'

type Labels = Dict['project']['idea']['stands']['diagram']

const COLS = 14
const ROWS = 11
const CELL = 40
// Irregular boundary of the already-cleared area, as the row where clearing begins in each column.
const EDGE = [8, 7, 7, 6, 6, 6, 5, 4, 4, 4, 3, 3, 2, 2]
// Cells cleared the following year: all but one sit inside the zone the model points at.
const NEXT = new Set(['2,5', '4,4', '6,3', '8,2', '10,1', '12,0', '7,1'])

function kind(col: number, row: number) {
  const edge = EDGE[col]
  if (row >= edge) return 'cleared'
  if (row >= edge - 2) return 'zone'
  return 'forest'
}

/** Stylised frontier: the model paints the zone ahead of the clearing, not the single cell that falls next. */
export function ZoneDiagram({ t }: { t: Labels }) {
  return (
    <figure className="zone-diagram">
      <svg viewBox={`0 0 ${COLS * CELL} ${ROWS * CELL}`} role="img" aria-label={t.caption}>
        {Array.from({ length: COLS * ROWS }, (_, i) => {
          const col = i % COLS
          const row = Math.floor(i / COLS)
          const k = kind(col, row)
          const next = NEXT.has(`${col},${row}`)
          return (
            <g key={i}>
              <rect x={col * CELL} y={row * CELL} width={CELL} height={CELL} className={`zd-${k}`} />
              {next && <rect x={col * CELL + 7} y={row * CELL + 7} width={CELL - 14} height={CELL - 14} rx={3} className="zd-next" />}
            </g>
          )
        })}
        {Array.from({ length: COLS + 1 }, (_, i) => (
          <line key={`v${i}`} x1={i * CELL} y1={0} x2={i * CELL} y2={ROWS * CELL} className="zd-grid" />
        ))}
        {Array.from({ length: ROWS + 1 }, (_, i) => (
          <line key={`h${i}`} x1={0} y1={i * CELL} x2={COLS * CELL} y2={i * CELL} className="zd-grid" />
        ))}
      </svg>
      <figcaption>
        <span><i className="swatch zd-sw-cleared" />{t.cleared}</span>
        <span><i className="swatch zd-sw-zone" />{t.zone}</span>
        <span><i className="swatch zd-sw-next" />{t.next}</span>
        <small>{t.caption}</small>
      </figcaption>
    </figure>
  )
}
