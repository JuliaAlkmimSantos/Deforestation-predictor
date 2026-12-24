'use client'

import { useEffect, useRef, useState } from 'react'
import { Pause, Play } from 'lucide-react'

const YEARS = Array.from({ length: 24 }, (_, i) => 2000 + i)

const AOI_META = {
  1: { lat: '02° 41′ S', lon: '51° 46′ W', town: 'Altamira · Xingu' },
  2: { lat: '06° 13′ S', lon: '50° 34′ W', town: 'Carajás · Parauapebas' },
} as const

export type ScrubberLabels = {
  play: string
  pause: string
  area: string
  source: string
  resolution: string
  legend: { forest: string; pasture: string; farming: string; water: string; urbanMining: string }
  note?: Partial<Record<number, string>>
}

type Props = {
  labels: ScrubberLabels
  defaultAoi?: 1 | 2
  autoplay?: boolean
  /** Hide the AOI switch (for a fixed-area embed). */
  lockAoi?: boolean
}

/** The "living map": one MapBiomas land-cover frame per year, scrubbed or auto-played. */
export function YearScrubber({ labels, defaultAoi = 1, autoplay = false, lockAoi = false }: Props) {
  const [aoi, setAoi] = useState<1 | 2>(defaultAoi)
  const [year, setYear] = useState(2000)
  const [playing, setPlaying] = useState(autoplay)
  const [ready, setReady] = useState(false)
  const timer = useRef<number | null>(null)

  // Preload every frame of the current area so scrubbing never flashes.
  useEffect(() => {
    let loaded = 0
    setReady(false)
    const images = YEARS.map((y) => {
      const img = new Image()
      img.onload = img.onerror = () => {
        loaded += 1
        if (loaded === YEARS.length) setReady(true)
      }
      img.src = `/story/landcover/aoi${aoi}/${y}.png`
      return img
    })
    return () => images.forEach((img) => (img.onload = img.onerror = null))
  }, [aoi])

  useEffect(() => {
    if (!playing) return
    timer.current = window.setInterval(() => {
      setYear((y) => (y >= 2023 ? 2000 : y + 1))
    }, 700)
    return () => {
      if (timer.current) window.clearInterval(timer.current)
    }
  }, [playing])

  const meta = AOI_META[aoi]
  const note = labels.note?.[year]

  return (
    <div className={`scrubber ${ready ? 'is-ready' : ''}`}>
      <div className="scrubber-stage">
        {YEARS.map((y) => (
          <img
            key={`${aoi}-${y}`}
            src={`/story/landcover/aoi${aoi}/${y}.png`}
            alt=""
            aria-hidden={y !== year}
            className={y === year ? 'is-current' : ''}
            draggable={false}
          />
        ))}
        <div className="field-note">
          <span className="field-note-year mono">{year}</span>
          <span className="field-note-line mono">AOI{aoi} · {meta.town}</span>
          <span className="field-note-line mono">{meta.lat} · {meta.lon}</span>
          <span className="field-note-line">{labels.source} · {labels.resolution}</span>
          {note && <span className="field-note-note">{note}</span>}
        </div>
      </div>
      <div className="scrubber-controls">
        <button
          type="button"
          className="scrubber-play"
          onClick={() => setPlaying((p) => !p)}
          aria-label={playing ? labels.pause : labels.play}
        >
          {playing ? <Pause size={16} /> : <Play size={16} />}
        </button>
        <input
          type="range"
          min={2000}
          max={2023}
          step={1}
          value={year}
          aria-label="Year"
          onChange={(event) => {
            setPlaying(false)
            setYear(Number(event.target.value))
          }}
        />
        <span className="scrubber-years mono">
          <span>2000</span>
          <span>2023</span>
        </span>
        {!lockAoi && (
          <div className="segmented" role="group" aria-label={labels.area}>
            {([1, 2] as const).map((n) => (
              <button key={n} type="button" aria-pressed={aoi === n} onClick={() => setAoi(n)}>
                AOI{n}
              </button>
            ))}
          </div>
        )}
      </div>
      <ul className="legend-row" aria-label="Legend">
        <li><i style={{ background: '#1f8d49' }} />{labels.legend.forest}</li>
        <li><i style={{ background: '#edde8e' }} />{labels.legend.pasture}</li>
        <li><i style={{ background: '#e974ed' }} />{labels.legend.farming}</li>
        <li><i style={{ background: '#2532e4' }} />{labels.legend.water}</li>
        <li><i style={{ background: '#d4271e' }} />{labels.legend.urbanMining}</li>
      </ul>
    </div>
  )
}
