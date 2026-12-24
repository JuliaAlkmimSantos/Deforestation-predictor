'use client'

import type { Dict, ResultStepContent } from '@/content/types'
import { ScrollStory } from './scroll-story'
import { ResultChart } from './charts/charts'
import { CellMap } from './cell-map'
import { CellMapPair } from './cell-map-pair'
import { Figure } from './figure'

type Props = {
  steps: ResultStepContent[]
  charts: Dict['ui']['charts']
  cellmap: Dict['ui']['cellmap']
  label: string
}

/** Results chapter: one shared visual slot that becomes a chart, the cell map, or a thesis figure. */
export function ResultsStory({ steps, charts, cellmap, label }: Props) {
  return (
    <ScrollStory
      label={label}
      steps={steps.map((s) => ({ kicker: s.kicker, title: s.title, text: s.text, caption: s.caption }))}
      render={(active) => {
        const v = steps[active].visual
        if (v.kind === 'chart') return <ResultChart type={v.chart} t={charts} />
        if (v.kind === 'pair') return <CellMapPair key="results-pair" labels={cellmap} aoi={v.aoi} models={['lstm']} highlight={v.highlight ?? null} />
        if (v.kind === 'figure') return <Figure src={v.src} alt={v.alt} ratio={v.ratio ?? '4/3'} fit="contain" className="figure-paper figure-tall" />
        return <CellMap key="results-map" labels={cellmap} mode="evaluate" defaultAoi={v.aoi} defaultModel={v.model} highlight={v.highlight ?? null} lockControls />
      }}
    />
  )
}
