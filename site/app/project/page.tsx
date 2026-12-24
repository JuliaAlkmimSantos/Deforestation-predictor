import type { Metadata } from 'next'
import { ProjectPage } from '@/components/pages/project'
import { en } from '@/content/en'

export const metadata: Metadata = { title: `${en.nav.project} · ${en.meta.title}`, description: en.meta.description }
export default function Page() {
  return <ProjectPage locale="en" />
}
