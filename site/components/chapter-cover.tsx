type Props = {
  /** Anchor id used by the nav, the rail and the scroll snap. */
  id: string
  index: number
  total: number
  kicker: string
  title: string
  text: string
  image: string
}

/**
 * Full-screen chapter cover. It sits behind the page: the previous chapter's
 * last screen scrolls up and uncovers it, it holds alone for a moment, then
 * the new chapter slides up over it. All of that is plain CSS (sticky + negative
 * margins); see `.cover-wrap` in globals.css.
 */
export function ChapterCover({ id, index, total, kicker, title, text, image }: Props) {
  const num = String(index + 1).padStart(2, '0')
  return (
    <div className="cover-wrap" aria-hidden="false">
      <div className="cover">
        <img className="cover-image" src={image} alt="" loading="lazy" />
        <div className="cover-shade" />
        <span className="cover-num mono" aria-hidden="true">{num}</span>
        <div className="cover-copy">
          <span className="eyebrow">{kicker} · {num} / {String(total).padStart(2, '0')}</span>
          <h2>{title}</h2>
          <p>{text}</p>
        </div>
      </div>
      {/* The point where the cover is fully visible: nav target and snap point. */}
      <span id={id} className="cover-anchor" />
    </div>
  )
}
