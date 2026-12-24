import type { Metadata } from 'next'
import { HomePage } from '@/components/pages/home'
import { pt } from '@/content/pt'

export const metadata: Metadata = { title: pt.meta.title, description: pt.meta.description }
export default function Page() {
  return <HomePage locale="pt" />
}
