import type { CellMapLabels, Outcome } from '@/components/cell-map'
import type { ScrubberLabels } from '@/components/year-scrubber'

export type Locale = 'en' | 'pt'

export type GraphNodeContent = { id: string; label: string; facts: { h: string; text: string }[] }
export type GraphEdgeContent = { from: string; to: string; label: string }

export type StepContent = { kicker?: string; title: string; text: string; caption?: string }

export type LearnedContent = { title: string; text: string; stat: string; statLabel: string }

export type ResultStepContent = StepContent & {
  /** Which visual the Results story shows for this step. */
  visual:
    | { kind: 'chart'; chart: 'testMetrics' | 'frontier' | 'profiles' | 'windows' | 'fire' }
    | { kind: 'map'; aoi: 1 | 2; model: 'cnn' | 'lstm'; highlight?: Outcome }
    | { kind: 'pair'; aoi: 1 | 2; highlight?: Outcome }
    | { kind: 'figure'; src: string; alt: string; ratio?: string }
}

export type Dict = {
  meta: { title: string; description: string }
  nav: { home: string; project: string; system: string; thesis: string; github: string; switchTo: string; chapters: string[] }
  footer: { by: string; code: string; thesis: string; linkedin: string; data: string }
  ui: {
    scrubber: ScrubberLabels
    cellmap: CellMapLabels
    compare: { before: string; after: string; aria: string }
    graph: { hint: string; close: string; eyebrow: string; nodes: GraphNodeContent[]; edges: GraphEdgeContent[] }
    charts: {
      testMetrics: { title: string; sub: string; accuracy: string; precision: string; recall: string; f1: string; foot: string }
      frontier: { title: string; sub: string; accuracy: string; caught: string }
      profiles: { title: string; sub: string; first: string; last: string; cnn: string; lstm: string; caught: string; missed: string; change: string; unit: string }
      windows: { title: string; sub: string; aoi1: string; aoi2cnn: string; aoi2lstm: string; foot: string; years: string }
      fire: { title: string; sub: string; missed: string; negative: string }
    }
    bands: { choose: string; items: [string, string, string, string]; caption: string }
    patch: { title: string; cell: string; patch: string; bands: string }
    blocks: { train: string; test: string; caption: string }
    details: string
  }
  home: {
    eyebrow: string
    title: string
    titleEm: string
    lede: string
    explore: string
    doorsEyebrow: string
    doorsTitle: string
    doorProject: { title: string; text: string; caption: string }
    doorSystem: { title: string; text: string; caption: string }
    band: { stat1: string; stat2: string; text: string; link: string }
    question: { eyebrow: string; text: string; link: string }
  }
  project: {
    intro: { eyebrow: string; title: string; titleEm: string; lede: string; enter: string }
    problem: {
      kicker: string; title: string; intro: string
      steps: StepContent[]
      living: { eyebrow: string; title: string; text: string }
      graph: { eyebrow: string; title: string; text: string }
      field: { eyebrow: string; title: string; text: string }
    }
    idea: {
      kicker: string; title: string; intro: string
      strip: [string, string, string]
      stripNote: string
      goal: { eyebrow: string; title: string; text: string; caption: string }
      stands: {
        eyebrow: string; title: string; stat1: string; stat1Label: string; stat2: string; stat2Label: string
        works: { eyebrow: string; title: string; text: string }
        missing: { eyebrow: string; title: string; text: string }
        diagram: { cleared: string; zone: string; next: string; caption: string }
      }
      timeline: { title: string; items: [string, string, string, string, string] }
      quote: { text: string; cite: string }
    }
    data: {
      kicker: string; title: string; intro: string
      overviewCaption: string
      areas: { name: string; tag: string; facts: string[] }[]
      recipe: { eyebrow: string; title: string; steps: StepContent[] }
      compare: { eyebrow: string; title: string; text: string; before: string; after: string }
      bands: { eyebrow: string; title: string; text: string }
      datasets: { eyebrow: string; title: string; rows: [string, string][] }
      roads: { title: string; text: string; caption: string }
    }
    methods: {
      kicker: string; title: string; intro: string
      patch: { eyebrow: string; title: string; text: string }
      models: { eyebrow: string; question: string; flow: string[]; details: string; figure: string }[]
      split: { eyebrow: string; title: string; text: string }
      cutoff: { eyebrow: string; title: string; text: string; captions: [string, string, string, string] }
      signals: { eyebrow: string; title: string; text: string; cnn: LearnedContent; lstm: LearnedContent }
      why: { eyebrow: string; title: string; items: [string, string, string]; more: string; link: string }
    }
    results: {
      kicker: string; title: string; intro: string
      steps: ResultStepContent[]
      slider: { eyebrow: string; title: string; text: string }
      variables: { title: string; items: [string, string, string] }
      next: { title: string; items: [string, string, string]; more: string }
      live: { eyebrow: string; title: string; text: string; area: string; window: string; model: string; run: string }
    }
    closing: { text: string; strong: string; link: string }
  }
  system: {
    intro: { eyebrow: string; title: string; titleEm: string; lede: string }
    journey: { eyebrow: string; title: string; text: string; labels: [string, string, string, string]; open: string; step: string; receives: string; inside: string; handsOver: string; from: string; to: string; backTo: string }
    nodes: { title: string; subtitle: string; role: string; receives: string; does: string[]; hands: string; note: string }[]
    training: { eyebrow: string; title: string; intro: string }
    flow: { eyebrow: string; title: string; text: string; caption: string }
    reproduce: { eyebrow: string; title: string; repo: string; steps: { tag: string; title: string; text: string; link: string }[]; note: string }
  }
}
