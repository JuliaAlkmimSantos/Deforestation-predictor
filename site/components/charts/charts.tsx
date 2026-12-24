'use client'

import { Bar, BarChart, CartesianGrid, LabelList, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { Dict } from '@/content/types'

// Site colours used as data colours: green for the CNN / baseline, terracotta for the frontier signal.
const FOREST = '#0F3B2E'
const MOSS = '#1F5C43'
const LEAF = '#3E8E63'
const TERRACOTTA = '#D2743F'
const RUST = '#B8552F'
const BROWN = '#8C4A2B'
const GRID = 'rgba(15,59,46,.18)'
const tick = { fontSize: 11, fill: FOREST }
const tip = { contentStyle: { background: '#F1DCC6', border: '1px solid #8C4A2B', borderRadius: 4, color: FOREST, fontSize: 12 } }

const frontier = [
  { name: 'AOI1 CNN', accuracy: 95, caught: 32 },
  { name: 'AOI1 CNN-LSTM', accuracy: 83, caught: 64 },
  { name: 'AOI2 CNN', accuracy: 95, caught: 13 },
  { name: 'AOI2 CNN-LSTM', accuracy: 96, caught: 17 },
]
const testMetrics = [
  { name: 'AOI1 CNN', accuracy: 93, precision: 92, recall: 92, f1: 92 },
  { name: 'AOI1 CNN-LSTM', accuracy: 83, precision: 83, recall: 83, f1: 83 },
  { name: 'AOI2 CNN', accuracy: 94, precision: 93, recall: 94, f1: 94 },
  { name: 'AOI2 CNN-LSTM', accuracy: 95, precision: 95, recall: 96, f1: 96 },
]
// Thesis Table 5, AOI1, average distance to past deforestation (30 m pixels).
const profileValues = {
  cnn: { caught: { first: 106.19, last: 20.08 }, missed: { first: 64.55, last: 36.2 } },
  lstm: { caught: { first: 47.98, last: 23.24 }, missed: { first: 131.02, last: 44.91 } },
}
const CAUGHT = '#3CCB4A'
const MISSED = '#D1332B'
const fire = [
  { name: 'AOI1 CNN', missed: 17.6, negative: 3.5 },
  { name: 'AOI1 CNN-LSTM', missed: 11.1, negative: 2.1 },
  { name: 'AOI2 CNN', missed: 20, negative: 6.3 },
  { name: 'AOI2 CNN-LSTM', missed: 21.1, negative: 5.7 },
]
// Percent of frontier cells caught per window (counts in the labels).
const windowsAoi1 = [
  { name: '5', aoi1: 38, label: '18 / 47' },
  { name: '10', aoi1: 14, label: '1 / 7' },
  { name: '15', aoi1: 17, label: '4 / 24' },
  { name: '20', aoi1: 32, label: '8 / 25' },
]
const windowsAoi2 = [
  { name: '5', cnn: 44, lstm: 22 },
  { name: '10', cnn: 0, lstm: 25 },
  { name: '15', cnn: 7, lstm: 0 },
  { name: '20', cnn: 13, lstm: 17 },
]

type ChartLabels = Dict['ui']['charts']

function Box({ title, sub, foot, children }: { title: string; sub: string; foot?: string; children: React.ReactNode }) {
  return (
    <div className="chart-box">
      <div className="chart-heading"><span>{title}</span><small>{sub}</small></div>
      {children}
      {foot && <p className="chart-footnote">{foot}</p>}
    </div>
  )
}

export function TestMetricsChart({ t }: { t: ChartLabels['testMetrics'] }) {
  return (
    <Box title={t.title} sub={t.sub} foot={t.foot}>
      <ResponsiveContainer width="100%" height={280}>
        <BarChart data={testMetrics} margin={{ top: 12, right: 8, left: -18, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 3" vertical={false} stroke={GRID} />
          <XAxis dataKey="name" tick={{ ...tick, fontSize: 10 }} axisLine={false} tickLine={false} />
          <YAxis domain={[0, 100]} tick={tick} axisLine={false} tickLine={false} />
          <Tooltip {...tip} formatter={(v) => `${v}%`} />
          <Legend wrapperStyle={{ fontSize: 11 }} />
          <Bar dataKey="accuracy" fill={FOREST} name={t.accuracy} />
          <Bar dataKey="precision" fill={MOSS} name={t.precision} />
          <Bar dataKey="recall" fill={LEAF} name={t.recall} />
          <Bar dataKey="f1" fill={BROWN} name={t.f1} />
        </BarChart>
      </ResponsiveContainer>
    </Box>
  )
}

export function FrontierChart({ t }: { t: ChartLabels['frontier'] }) {
  return (
    <Box title={t.title} sub={t.sub}>
      <ResponsiveContainer width="100%" height={285}>
        <BarChart data={frontier} margin={{ top: 24, right: 12, left: -18, bottom: 6 }}>
          <CartesianGrid strokeDasharray="3 3" vertical={false} stroke={GRID} />
          <XAxis dataKey="name" tick={{ ...tick, fontSize: 10 }} axisLine={false} tickLine={false} />
          <YAxis domain={[0, 100]} tick={tick} axisLine={false} tickLine={false} unit="%" />
          <Tooltip {...tip} formatter={(v) => `${v}%`} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          <Bar dataKey="accuracy" name={t.accuracy} fill={MOSS} radius={[4, 4, 0, 0]}>
            <LabelList dataKey="accuracy" position="top" formatter={(v) => `${v}%`} style={{ fontSize: 11, fill: FOREST }} />
          </Bar>
          <Bar dataKey="caught" name={t.caught} fill={TERRACOTTA} radius={[4, 4, 0, 0]}>
            <LabelList dataKey="caught" position="top" formatter={(v) => `${v}%`} style={{ fontSize: 11, fill: FOREST }} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </Box>
  )
}

export function ProfileChart({ t }: { t: ChartLabels['profiles'] }) {
  // Dumbbell chart: one row per (model, outcome); hollow dot = first year, filled dot = last year.
  const W = 560, L = 150, R = 74, max = 160
  const x = (v: number) => L + (v / max) * (W - L - R)
  const groups = [
    { key: 'cnn', name: t.cnn, colour: LEAF },
    { key: 'lstm', name: t.lstm, colour: TERRACOTTA },
  ] as const
  const top = 4, headH = 36, rowH = 36, groupGap = 14
  const groupY = (gi: number) => top + gi * (headH + 2 * rowH + groupGap)
  const rows = groups.flatMap((g, gi) =>
    (['caught', 'missed'] as const).map((o, oi) => ({ g, o, y: groupY(gi) + headH + oi * rowH, v: profileValues[g.key][o] })),
  )
  const H = groupY(2) - groupGap
  return (
    <Box title={t.title} sub={t.sub}>
      <svg viewBox={`0 0 ${W} ${H + 26}`} className="dumbbell" role="img" aria-label={t.title}>
        {[0, 40, 80, 120, 160].map((v) => (
          <g key={v}>
            <line x1={x(v)} x2={x(v)} y1={top} y2={H} stroke={GRID} strokeDasharray="3 3" />
            <text x={x(v)} y={H + 14} textAnchor="middle" className="db-tick">{v}</text>
          </g>
        ))}
        <text x={W - 4} y={top + 12} textAnchor="end" className="db-tick">{t.change}</text>
        {groups.map((g, gi) => {
          const y = groupY(gi)
          return (
            <g key={g.key}>
              <rect x={0} y={y + 2} width={6} height={headH + 2 * rowH - 18} rx={2} fill={g.colour} />
              <text x={14} y={y + 16} className="db-model" fill={g.key === 'cnn' ? MOSS : RUST}>{g.name}</text>
            </g>
          )
        })}
        {rows.map(({ g, o, y, v }) => {
          const c = o === 'caught' ? CAUGHT : MISSED
          return (
            <g key={g.key + o}>
              <circle cx={24} cy={y} r={5} fill={c} />
              <text x={34} y={y + 4} className="db-label">{o === 'caught' ? t.caught : t.missed}</text>
              <line x1={x(v.first)} x2={x(v.last) + 7} y1={y} y2={y} stroke={c} strokeWidth={3} opacity={0.55} />
              <circle cx={x(v.first)} cy={y} r={6} fill="#F1E3D1" stroke={c} strokeWidth={2.5} />
              <circle cx={x(v.last)} cy={y} r={6.5} fill={c} />
              <text x={x(v.first)} y={y - 10} textAnchor="middle" className="db-val">{Math.round(v.first)}</text>
              <text x={x(v.last)} y={y - 10} textAnchor="middle" className="db-val">{Math.round(v.last)}</text>
              <text x={W - 4} y={y + 4} textAnchor="end" className="db-change">{(v.last - v.first).toFixed(0).replace('-', '−')}</text>
            </g>
          )
        })}
      </svg>
      <div className="db-legend">
        <span><i className="db-open" />{t.first}</span>
        <span><i className="db-fill" />{t.last}</span>
        <span className="db-unit">{t.unit}</span>
      </div>
    </Box>
  )
}

export function WindowChart({ t }: { t: ChartLabels['windows'] }) {
  return (
    <Box title={t.title} sub={t.sub} foot={t.foot}>
      <div className="chart-pair">
        <ResponsiveContainer width="100%" height={220}>
          <BarChart data={windowsAoi1} margin={{ top: 22, right: 8, left: -22, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} stroke={GRID} />
            <XAxis dataKey="name" tick={tick} axisLine={false} tickLine={false} unit={` ${t.years}`} />
            <YAxis domain={[0, 60]} tick={tick} axisLine={false} tickLine={false} unit="%" />
            <Tooltip {...tip} formatter={(v) => `${v}%`} />
            <Bar dataKey="aoi1" name={t.aoi1} fill={MOSS} radius={[4, 4, 0, 0]}>
              <LabelList dataKey="label" position="top" style={{ fontSize: 10, fill: FOREST }} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <ResponsiveContainer width="100%" height={220}>
          <BarChart data={windowsAoi2} margin={{ top: 22, right: 8, left: -22, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} stroke={GRID} />
            <XAxis dataKey="name" tick={tick} axisLine={false} tickLine={false} unit={` ${t.years}`} />
            <YAxis domain={[0, 60]} tick={tick} axisLine={false} tickLine={false} unit="%" />
            <Tooltip {...tip} formatter={(v) => `${v}%`} />
            <Legend wrapperStyle={{ fontSize: 11 }} />
            <Bar dataKey="cnn" name={t.aoi2cnn} fill={BROWN} radius={[4, 4, 0, 0]} />
            <Bar dataKey="lstm" name={t.aoi2lstm} fill={TERRACOTTA} radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </Box>
  )
}

export function FireChart({ t }: { t: ChartLabels['fire'] }) {
  return (
    <Box title={t.title} sub={t.sub}>
      <ResponsiveContainer width="100%" height={280}>
        <BarChart data={fire} margin={{ top: 18, right: 12, left: -16, bottom: 6 }}>
          <CartesianGrid strokeDasharray="3 3" vertical={false} stroke={GRID} />
          <XAxis dataKey="name" tick={{ ...tick, fontSize: 10 }} axisLine={false} tickLine={false} />
          <YAxis tick={tick} axisLine={false} tickLine={false} unit="%" />
          <Tooltip {...tip} formatter={(v) => `${v}%`} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          <Bar dataKey="missed" name={t.missed} fill={RUST} radius={[4, 4, 0, 0]}>
            <LabelList dataKey="missed" position="top" formatter={(v) => `${v}%`} style={{ fontSize: 11, fill: FOREST }} />
          </Bar>
          <Bar dataKey="negative" name={t.negative} fill={MOSS} radius={[4, 4, 0, 0]}>
            <LabelList dataKey="negative" position="top" formatter={(v) => `${v}%`} style={{ fontSize: 11, fill: FOREST }} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </Box>
  )
}

export function ResultChart({ type, t }: { type: 'testMetrics' | 'frontier' | 'profiles' | 'windows' | 'fire'; t: ChartLabels }) {
  if (type === 'testMetrics') return <TestMetricsChart t={t.testMetrics} />
  if (type === 'frontier') return <FrontierChart t={t.frontier} />
  if (type === 'profiles') return <ProfileChart t={t.profiles} />
  if (type === 'windows') return <WindowChart t={t.windows} />
  return <FireChart t={t.fire} />
}
