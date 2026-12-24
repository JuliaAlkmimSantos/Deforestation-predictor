import { ArrowUpRight, MoveRight } from 'lucide-react'
import type { Locale } from '@/content/types'
import { getDict, github } from '@/lib/i18n'
import { Figure } from '@/components/figure'
import { Footer, SiteNav } from '@/components/site'
import { SystemPipeline } from '@/components/system-pipeline'
import { ArchitectureFlow, BlockSplit, PatchDiagram } from '@/components/diagrams'

export function SystemPage({ locale }: { locale: Locale }) {
  const d = getDict(locale)
  const s = d.system
  const m = d.project.methods
  return (
    <main className="page">
      <SiteNav locale={locale} dict={d} path="/system" />
      <header className="hero hero-short hero-light">
        <img className="hero-image" src="/story/data-grip-roads.png" alt="" />
        <div className="hero-shade" />
        <div className="hero-copy">
          <span className="eyebrow">{s.intro.eyebrow}</span>
          <h1>{s.intro.title} <em>{s.intro.titleEm}</em></h1>
          <p>{s.intro.lede}</p>
        </div>
      </header>

      <section className="chapter chapter-light">
        <div className="chapter-head">
          <span className="eyebrow">{s.journey.eyebrow}</span>
          <h2>{s.journey.title}</h2>
          <p>{s.journey.text}</p>
        </div>
        <SystemPipeline nodes={s.nodes} t={s.journey} close={d.ui.graph.close} />
      </section>

      {/* Training details: input patch, the two architectures, spatial split, threshold. */}
      <section className="chapter chapter-dark training" id="training">
        <div className="chapter-head">
          <span className="eyebrow">{s.training.eyebrow}</span>
          <h2>{s.training.title}</h2>
          <p>{s.training.intro}</p>
        </div>

        <div className="two-col align-center">
          <PatchDiagram t={d.ui.patch} />
          <div>
            <span className="eyebrow">{m.patch.eyebrow}</span>
            <h3>{m.patch.title}</h3>
            <p>{m.patch.text}</p>
          </div>
        </div>

        <div className="models">
          {m.models.map((model) => (
            <article key={model.eyebrow}>
              <span className="eyebrow">{model.eyebrow}</span>
              <h3>{model.question}</h3>
              <ArchitectureFlow boxes={model.flow} />
              <p>{model.details}</p>
              <details>
                <summary>{d.ui.details}</summary>
                <Figure src={model.figure} alt={model.eyebrow} ratio="1410/2400" fit="contain" className="figure-paper" />
              </details>
            </article>
          ))}
        </div>

        <div className="two-col align-center">
          <div>
            <span className="eyebrow">{m.split.eyebrow}</span>
            <h3>{m.split.title}</h3>
            <p>{m.split.text}</p>
          </div>
          <BlockSplit t={d.ui.blocks} />
        </div>

        <div className="panel panel-moss cutoff">
          <div>
            <span className="eyebrow">{m.cutoff.eyebrow}</span>
            <h3>{m.cutoff.title}</h3>
            <p>{m.cutoff.text}</p>
          </div>
          <div className="roc-grid">
            {['aoi1_cnn', 'aoi1_lstm', 'aoi2_cnn', 'aoi2_lstm'].map((k, i) => (
              <Figure key={k} src={`/figures/fig_roc_${k}.png`} alt={m.cutoff.captions[i]} caption={m.cutoff.captions[i]} ratio="567/455" className="figure-paper" />
            ))}
          </div>
        </div>
      </section>

      <section className="chapter chapter-dark">
        <div className="two-col align-center">
          <div>
            <span className="eyebrow">{s.flow.eyebrow}</span>
            <h2>{s.flow.title}</h2>
            <p>{s.flow.text}</p>
          </div>
          <Figure src="/figures/fig_pipeline_flowchart.png" alt={s.flow.caption} caption={s.flow.caption} ratio="630/562" fit="contain" className="figure-paper" />
        </div>
      </section>

      <section className="chapter chapter-light reproduce">
        <div className="chapter-head">
          <span className="eyebrow">{s.reproduce.eyebrow}</span>
          <h2>{s.reproduce.title}</h2>
          <a href={github} target="_blank" rel="noreferrer" className="link-arrow">{s.reproduce.repo} <ArrowUpRight size={15} /></a>
        </div>
        <ol className="repro-steps">
          {s.reproduce.steps.map((step) => (
            <li key={step.tag}>
              <span className="eyebrow">{step.tag}</span>
              <h3>{step.title}</h3>
              <p>{step.text}</p>
              <a href={github} target="_blank" rel="noreferrer" className="link-arrow">{step.link} <MoveRight size={15} /></a>
            </li>
          ))}
        </ol>
        <p className="note">{s.reproduce.note}</p>
      </section>
      <Footer locale={locale} dict={d} />
    </main>
  )
}
