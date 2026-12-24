import type { Metadata } from 'next'
import { SystemPage } from '@/components/pages/system'
import { pt } from '@/content/pt'

export const metadata: Metadata = { title: `${pt.nav.system} · ${pt.meta.title}`, description: pt.meta.description }
export default function Page() {
  return <SystemPage locale="pt" />
}
