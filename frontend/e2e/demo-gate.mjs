// The public demo's way in and out: the team sign-in page is its front door.
//   open the demo address -> the sign-in page; its "Try the live demo" -> straight into the dashboard (no page between);
//   a refresh stays in; "Exit demo" -> back to the sign-in page. Without a sign-in page (local) it opens straight in.
// Usage: UI_URL=https://jira-pulse-demo.<you>.workers.dev node e2e/demo-gate.mjs
import { chromium } from 'playwright-core'

const BASE = (process.env.UI_URL ?? 'http://127.0.0.1:8020').replace(/\/$/, '')
const session = await (await fetch(`${BASE}/api/session`)).json()
const signIn = session.demo?.sign_in_url
const browser = await chromium.launch({ channel: 'chrome', headless: true })
const page = await (await browser.newContext({ viewport: { width: 1280, height: 800 } })).newPage()
const results = []
const check = (name, ok, extra = '') => { results.push(ok); console.log(`${ok ? '✓' : '✗'} ${name}${ok ? '' : `  (${extra})`}`) }
const dashboard = page.getByText('Where sprint work is sitting')

if (!signIn) {
  await page.goto(BASE)
  await dashboard.waitFor({ timeout: 60000 })
  check('no sign-in page configured: opens straight in', true)
  check('no Exit demo without a sign-in page', (await page.locator('.exit-demo-btn').count()) === 0)
} else {
  const host = new URL(signIn).host
  await page.goto(BASE)
  await page.waitForURL((u) => u.host === host, { timeout: 30000 })
  check('opening the demo address goes to the sign-in page', new URL(page.url()).host === host, page.url())
  const tryDemo = page.getByRole('link', { name: /Try the live demo/ })
  await tryDemo.waitFor({ timeout: 30000 })
  check('the sign-in page has Sign in with Google and Try the live demo',
    (await page.getByRole('button', { name: /Sign in with Google/ }).count()) > 0 && (await tryDemo.count()) > 0)
  await tryDemo.first().click()
  await dashboard.waitFor({ timeout: 60000 })
  check('Try the live demo goes straight into the dashboard', !page.url().includes('enter=1'), page.url())
  check('no in-between page', (await page.getByRole('heading', { name: 'Sign in to Jira Pulse' }).count()) === 0)
  await page.reload()
  await dashboard.waitFor({ timeout: 60000 })
  check('a refresh stays in the demo', new URL(page.url()).host === new URL(BASE).host)
  await page.locator('.exit-demo-btn').click()
  await page.waitForURL((u) => u.host === host, { timeout: 30000 })
  check('Exit demo goes back to the sign-in page', new URL(page.url()).host === host, page.url())
}
await browser.close()
console.log(`${results.filter(Boolean).length}/${results.length} demo way-in/way-out checks passed`)
process.exit(results.every(Boolean) ? 0 : 1)
