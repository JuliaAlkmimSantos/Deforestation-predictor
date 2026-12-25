import Link from 'next/link'
import { ArrowDownRight, ArrowRight } from 'lucide-react'
import type { Locale } from '@/content/types'
import { getDict, localePath } from '@/lib/i18n'
import { Figure } from '@/components/figure'
import { ZoneDiagram } from '@/components/zone-diagram'
import { Footer, SiteNav } from '@/components/site'
import { ScrollStory } from '@/components/scroll-story'
import { YearScrubber } from '@/components/year-scrubber'
import { CausalGraph } from '@/components/causal-graph'
import { CellMap } from '@/components/cell-map'
import { ImageCompare } from '@/components/image-compare'
import { BandSelector, BandStack } from '@/components/diagrams'
import { ResultChart } from '@/components/charts/charts'
import { ResultsStory } from '@/components/results-story'
import { ChapterCover } from '@/components/chapter-cover'
import { ChapterRail } from '@/components/chapter-rail'

const PROBLEM_IMAGES = ['/story/problem-1-canopy.png', '/story/problem-2-pasture.png', '/story/problem-3-roads.png', '/story/problem-4-mining.png', '/story/problem-5-fire.png']
const TIMELINE_IMAGES = ['/figures/fig_dataset_predictor_example.png', '/figures/fig_roc_aoi1_lstm.png', '/figures/fig_band_deforestation_2000.png', '/story/data-aoi2-satellite.png', '/figures/fig_profiles_aoi1_cnn.png']
const NEXT_IMAGES = ['/story/problem-5-fire.png', '/story/problem-3-roads.png', '/figures/fig_arch_cnn_lstm.png']
const COVER_IMAGES = ['/story/hero-aoi1-satellite.png', '/story/problem-3-roads.png', '/story/data-aoi2-satellite.png', '/story/data-grip-roads.png', '/story/observed-2023/aoi1.png']
const VARIABLE_IMAGES = ['/story/results-var-pasture.png', '/story/results-var-mining.png', '/story/results-var-roads.png']

export function ProjectPage({ locale }: { locale: Locale }) {
  const d = getDict(locale)
  const p = d.project
  const chapters = ['problem', 'idea', 'data', 'methods', 'results'].map((id, i) => ({ id, label: d.nav.chapters[i] }))

  return (
    <main className="page">
      <SiteNav locale={locale} dict={d} path="/project" />
      <ChapterRail chapters={chapters} />

      <header className="hero hero-full">
        <img className="hero-image" src="/story/data-aoi1-satellite.png" alt="" />
        <div className="hero-shade" />
        <div className="hero-copy">
          <span className="eyebrow">{p.intro.eyebrow}</span>
          <h1>{p.intro.title} <em>{p.intro.titleEm}</em></h1>
          <p>{p.intro.lede}</p>
          <a href="#problem" className="link-arrow">{p.intro.enter} <ArrowDownRight size={18} /></a>
        </div>
      </header>

      {/* ---------------------------------------------------------------- 1 · Problem */}
      <ChapterCover id="problem" index={0} total={5} kicker={p.problem.kicker} title={p.problem.title} text={p.problem.intro} image={COVER_IMAGES[0]} />
      <section className="chapter chapter-dark" data-chapter="problem">
        <ScrollStory
          label={p.problem.title}
          steps={p.problem.steps.map((s, i) => ({
            ...s,
            visual: <Figure src={PROBLEM_IMAGES[i]} alt={s.title} ratio="4/5" className="figure-tall" priority={i === 0} />,
          }))}
        />
        <div className="block">
          <div className="block-head">
            <span className="eyebrow">{p.problem.living.eyebrow}</span>
            <h3>{p.problem.living.title}</h3>
            <p>{p.problem.living.text}</p>
          </div>
          <YearScrubber labels={d.ui.scrubber} />
        </div>
        <div className="block">
          <div className="block-head">
            <span className="eyebrow">{p.problem.graph.eyebrow}</span>
            <h3>{p.problem.graph.title}</h3>
            <p>{p.problem.graph.text}</p>
          </div>
          <CausalGraph t={d.ui.graph} />
        </div>
        <div className="band band-light band-text">
          <div>
            <span className="eyebrow">{p.problem.field.eyebrow}</span>
            <h3>{p.problem.field.title}</h3>
          </div>
          <p className="lead">{p.problem.field.text}</p>
        </div>
      </section>

      {/* ---------------------------------------------------------------- 2 · Idea */}
      <ChapterCover id="idea" index={1} total={5} kicker={p.idea.kicker} title={p.idea.title} text={p.idea.intro} image={COVER_IMAGES[1]} />
      <section className="chapter chapter-light" data-chapter="idea">
        <ol className="strip">
          {[
            ['/story/landcover/aoi2/2022.png', '1024/913'],
            ['/figures/fig_band_pasture_2000.png', '408/367'],
            ['/figures/fig_map_aoi1_lstm.png', '1024/913'],
          ].map(([src, ratio], i) => (
            <li key={src}>
              <Figure src={src} alt={p.idea.strip[i]} ratio={ratio} />
              <p>{p.idea.strip[i]}</p>
            </li>
          ))}
        </ol>
        <p className="strip-note">{p.idea.stripNote}</p>

        <div className="panel panel-dark goal">
          <div>
            <span className="eyebrow">{p.idea.goal.eyebrow}</span>
            <h3>{p.idea.goal.title}</h3>
            <p>{p.idea.goal.text}</p>
          </div>
          <Figure src="/story/problem-3-roads.png" alt={p.idea.goal.caption} caption={p.idea.goal.caption} ratio="4/5" />
        </div>

        <div className="stands">
          <div className="block-head">
            <span className="eyebrow">{p.idea.stands.eyebrow}</span>
            <h3>{p.idea.stands.title}</h3>
          </div>
          <div className="stats">
            <div><strong>{p.idea.stands.stat1}</strong><span>{p.idea.stands.stat1Label}</span></div>
            <div><strong>{p.idea.stands.stat2}</strong><span>{p.idea.stands.stat2Label}</span></div>
          </div>
          <div className="zone-row">
            <ZoneDiagram t={p.idea.stands.diagram} />
            <div className="wm">
              <div>
                <span className="eyebrow">{p.idea.stands.works.eyebrow}</span>
                <h4>{p.idea.stands.works.title}</h4>
                <p>{p.idea.stands.works.text}</p>
              </div>
              <div>
                <span className="eyebrow">{p.idea.stands.missing.eyebrow}</span>
                <h4>{p.idea.stands.missing.title}</h4>
                <p>{p.idea.stands.missing.text}</p>
              </div>
            </div>
          </div>
        </div>

        <div className="timeline">
          <h3>{p.idea.timeline.title}</h3>
          <ol>
            {p.idea.timeline.items.map((item, i) => (
              <li key={item}>
                <span className="mono">{String(i + 1).padStart(2, '0')}</span>
                <Figure src={TIMELINE_IMAGES[i]} alt={item} ratio="4/3" />
                <p>{item}</p>
              </li>
            ))}
          </ol>
        </div>

        <blockquote className="quote">
          <p>“{p.idea.quote.text}”</p>
          <cite>{p.idea.quote.cite}</cite>
        </blockquote>
      </section>

      {/* ---------------------------------------------------------------- 3 · Data */}
      <ChapterCover id="data" index={2} total={5} kicker={p.data.kicker} title={p.data.title} text={p.data.intro} image={COVER_IMAGES[2]} />
      <section className="chapter chapter-dark" data-chapter="data">
        <Figure src="/story/data-aoi-overview.png" alt={p.data.overviewCaption} caption={p.data.overviewCaption} ratio="16/9" className="figure-wide" />
        <div className="postcards">
          {p.data.areas.map((area, i) => (
            <article key={area.name}>
              <Figure src={`/story/data-aoi${i + 1}-satellite.png`} alt={area.name} ratio="1024/913" />
              <div>
                <span className="eyebrow">{area.name}</span>
                <h3>{area.tag}</h3>
                <ul>{area.facts.map((f) => <li key={f}>{f}</li>)}</ul>
              </div>
            </article>
          ))}
        </div>

        <div className="block">
          <div className="block-head">
            <span className="eyebrow">{p.data.recipe.eyebrow}</span>
            <h3>{p.data.recipe.title}</h3>
          </div>
          <ScrollStory
            label={p.data.recipe.title}
            steps={p.data.recipe.steps.map((s, i) => ({
              ...s,
              visual: [
                <Figure key="a" src="/story/landcover/aoi2/2022.png" alt={s.title} ratio="1024/913" />,
                <Figure key="b" src="/story/data-2-binary-mask.png" alt={s.title} ratio="1024/913" />,
                <Figure key="c" src="/figures/fig_band_pasture_2000.png" alt={s.title} ratio="408/367" />,
                <BandStack key="d" />,
                <CellMap key="e" labels={d.ui.cellmap} mode="labels" defaultAoi={1} lockControls />,
              ][i],
            }))}
          />
        </div>

        <div className="block">
          <div className="block-head">
            <span className="eyebrow">{p.data.compare.eyebrow}</span>
            <h3>{p.data.compare.title}</h3>
            <p>{p.data.compare.text}</p>
          </div>
          <ImageCompare before="/story/data-aoi2-satellite.png" after="/story/landcover/aoi2/2022.png" beforeLabel={p.data.compare.before} afterLabel={p.data.compare.after} alt="AOI2" ariaLabel={d.ui.compare.aria} />
        </div>

        <div className="block panel panel-moss">
          <div className="block-head">
            <span className="eyebrow">{p.data.bands.eyebrow}</span>
            <h3>{p.data.bands.title}</h3>
            <p>{p.data.bands.text}</p>
          </div>
          <BandSelector t={d.ui.bands} />
        </div>

        <div className="two-col">
          <div className="datasets">
            <span className="eyebrow">{p.data.datasets.eyebrow}</span>
            <h3>{p.data.datasets.title}</h3>
            <dl>
              {p.data.datasets.rows.map(([k, v]) => (
                <div key={k}><dt>{k}</dt><dd>{v}</dd></div>
              ))}
            </dl>
          </div>
          <div className="band band-light roads-note">
            <Figure src="/story/data-grip-roads.png" alt={p.data.roads.caption} caption={p.data.roads.caption} ratio="1024/913" />
            <div>
              <h3>{p.data.roads.title}</h3>
              <p>{p.data.roads.text}</p>
            </div>
          </div>
        </div>
      </section>

      {/* ---------------------------------------------------------------- 4 · Methods */}
      <ChapterCover id="methods" index={3} total={5} kicker={p.methods.kicker} title={p.methods.title} text={p.methods.intro} image={COVER_IMAGES[3]} />
      <section className="chapter chapter-light" data-chapter="methods">
        <div className="two-col align-center">
          <div>
            <span className="eyebrow">{p.methods.signals.eyebrow}</span>
            <h3>{p.methods.signals.title}</h3>
            <p>{p.methods.signals.text}</p>
          </div>
          <ResultChart type="profiles" t={d.ui.charts} />
        </div>

        <div className="models learned">
          {([['cnn', p.methods.signals.cnn, p.methods.models[0].eyebrow], ['lstm', p.methods.signals.lstm, p.methods.models[1].eyebrow]] as const).map(([key, m, label]) => (
            <article key={key} className={`learned-${key}`}>
              <span className="eyebrow">{label}</span>
              <h3>{m.title}</h3>
              <strong className="learned-stat">{m.stat}</strong>
              <span className="learned-stat-label">{m.statLabel}</span>
              <p>{m.text}</p>
            </article>
          ))}
        </div>

        <div className="panel panel-dark why">
          <div>
            <span className="eyebrow">{p.methods.why.eyebrow}</span>
            <h3>{p.methods.why.title}</h3>
            <p className="why-more">{p.methods.why.more}</p>
            <Link href={`${localePath(locale, '/system')}#training`} className="link-arrow">{p.methods.why.link} <ArrowRight size={17} /></Link>
          </div>
          <ol className="why-list">
            {p.methods.why.items.map((item, i) => (
              <li key={i}><span className="mono">{String(i + 1).padStart(2, '0')}</span><p>{item}</p></li>
            ))}
          </ol>
        </div>
      </section>

      {/* ---------------------------------------------------------------- 5 · Results */}
      <ChapterCover id="results" index={4} total={5} kicker={p.results.kicker} title={p.results.title} text={p.results.intro} image={COVER_IMAGES[4]} />
      <section className="chapter chapter-dark" data-chapter="results">
        <ResultsStory steps={p.results.steps} charts={d.ui.charts} cellmap={d.ui.cellmap} label={p.results.title} />

        <div className="block">
          <div className="block-head">
            <span className="eyebrow">{p.results.slider.eyebrow}</span>
            <h3>{p.results.slider.title}</h3>
            <p>{p.results.slider.text}</p>
          </div>
          <CellMap labels={d.ui.cellmap} mode="compare" defaultAoi={1} defaultModel="lstm" />
        </div>

        <div className="tiles">
          <h3>{p.results.variables.title}</h3>
          <ul>
            {p.results.variables.items.map((item, i) => (
              <li key={item}>
                <Figure src={VARIABLE_IMAGES[i]} alt={item} ratio="4/3" className="figure-paper" />
                <p>{item}</p>
              </li>
            ))}
          </ul>
        </div>


        <div className="tiles">
          <h3>{p.results.next.title}</h3>
          <ul>
            {p.results.next.items.map((item, i) => (
              <li key={item}>
                <Figure src={NEXT_IMAGES[i]} alt={item} ratio="4/3" />
                <p>{item}</p>
              </li>
            ))}
          </ul>
          <p className="tiles-more">{p.results.next.more}</p>
        </div>

        <div className="panel panel-moss live">
          <div>
            <span className="eyebrow">{p.results.live.eyebrow}</span>
            <h3>{p.results.live.title}</h3>
            <p>{p.results.live.text}</p>
            <div className="live-controls">
              <label>{p.results.live.area}<select disabled><option>AOI1</option><option>AOI2</option></select></label>
              <label>{p.results.live.window}<select disabled><option>2001–2022 → 2023</option></select></label>
              <label>{p.results.live.model}<select disabled><option>CNN</option><option>CNN-LSTM</option></select></label>
              <button type="button" disabled>{p.results.live.run}</button>
            </div>
          </div>
          <Figure src="/story/observed-2023/aoi2.png" alt="" ratio="1024/913" />
        </div>
      </section>

      <footer className="closing">
        <p>{p.closing.text}<br /><strong>{p.closing.strong}</strong></p>
        <Link href={localePath(locale, '/system')} className="link-arrow">{p.closing.link} <ArrowRight size={17} /></Link>
      </footer>
      <Footer locale={locale} dict={d} />
    </main>
  )
}
