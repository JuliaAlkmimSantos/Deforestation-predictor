import type { Metadata } from 'next'
import { ProjectPage } from '@/components/pages/project'
import { pt } from '@/content/pt'

export const metadata: Metadata = { title: `${pt.nav.project} · ${pt.meta.title}`, description: pt.meta.description }
export default function Page() {
  return <ProjectPage locale="pt" />
}
