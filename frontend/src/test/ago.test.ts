import { describe, expect, it } from 'vitest'
import { ago } from '../components/MyDashboard'

describe('ago', () => {
  const t = Date.parse('2026-11-18T06:00:00Z')
  it('says how old the Jira data is', () => {
    expect(ago('2026-11-18T06:00:00+00:00', t + 5_000)).toBe(' · updated just now')
    expect(ago('2026-11-18T06:00:00+00:00', t + 40_000)).toBe(' · updated 40 s ago')
    expect(ago('2026-11-18T06:00:00+00:00', t + 180_000)).toBe(' · updated 3 min ago')
  })
  it('shows nothing when the time is unknown', () => {
    expect(ago(null, t)).toBe('')
    expect(ago('not a date', t)).toBe('')
  })
})
