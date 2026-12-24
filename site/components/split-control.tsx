'use client'

import { useRef } from 'react'

type Props = { value: number; onChange: (v: number) => void; label: string }

/**
 * Drag layer for before/after comparisons. Pointer (mouse, pen, touch) drags anywhere
 * on the image move the split; vertical touch scrolling still works (touch-action: pan-y).
 * A visually hidden range input keeps the control usable from the keyboard.
 */
export function SplitControl({ value, onChange, label }: Props) {
  const layer = useRef<HTMLDivElement>(null)
  const dragging = useRef(false)

  const update = (clientX: number) => {
    const r = layer.current?.getBoundingClientRect()
    if (!r || r.width === 0) return
    onChange(Math.min(100, Math.max(0, ((clientX - r.left) / r.width) * 100)))
  }

  return (
    <>
      <div
        ref={layer}
        className="split-layer"
        aria-hidden="true"
        onPointerDown={(e) => {
          dragging.current = true
          e.currentTarget.setPointerCapture(e.pointerId)
          update(e.clientX)
        }}
        onPointerMove={(e) => dragging.current && update(e.clientX)}
        onPointerUp={() => (dragging.current = false)}
        onPointerCancel={() => (dragging.current = false)}
      />
      <input
        className="split-input"
        type="range"
        min={0}
        max={100}
        value={Math.round(value)}
        aria-label={label}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </>
  )
}
