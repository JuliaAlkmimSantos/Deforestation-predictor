import type { Metadata } from 'next'
import { SystemPage } from '@/components/pages/system'
import { en } from '@/content/en'

export const metadata: Metadata = { title: `${en.nav.system} · ${en.meta.title}`, description: en.meta.description }
export default function Page() {
  return <SystemPage locale="en" />
}
