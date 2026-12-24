'use client'

import { useEffect, useRef, useState } from 'react'

type Props = {
  src: string
  alt: string
  caption?: string
  ratio?: string
  fit?: 'cover' | 'contain'
  className?: string
  priority?: boolean
}

/** Image with a visible, named placeholder when the file is missing. */
export function Figure({ src, alt, caption, ratio = '4/3', fit = 'cover', className = '', priority = false }: Props) {
  const [failed, setFailed] = useState(false)
  const ref = useRef<HTMLImageElement>(null)
  const path = src.startsWith('/') ? src : `/${src}`

  useEffect(() => {
    setFailed(false)
    const img = ref.current
    if (img?.complete && img.naturalWidth === 0) setFailed(true)
  }, [src])

  return (
    <figure className={`figure ${className}`}>
      <div className="figure-visual" style={{ aspectRatio: ratio }}>
        {!failed ? (
          <img
            ref={ref}
            src={path}
            alt={alt}
            loading={priority ? 'eager' : 'lazy'}
            style={{ objectFit: fit }}
            onError={() => setFailed(true)}
          />
        ) : (
          <div className="figure-placeholder" role="img" aria-label={alt}>
            <span>{path.replace(/^\//, '')}</span>
            <small>{alt}</small>
          </div>
        )}
      </div>
      {caption && <figcaption>{caption}</figcaption>}
    </figure>
  )
}
