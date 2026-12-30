import { useState, type FormEvent } from 'react'
import { login } from '../api'

/** Shown when AUTH_MODE=password and nobody is signed in. */
export function Login({ onDone }: { onDone: () => void }) {
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const submit = async (e: FormEvent) => {
    e.preventDefault()
    setBusy(true); setError('')
    try {
      await login(email, password)
      onDone()
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <div className="login-page">
      <form className="login-card" onSubmit={submit}>
        <img className="logo big-logo" src="/favicon.svg" alt="" aria-hidden />
        <h1>Jira Pulse</h1>
        <p className="muted">Sign in with your work email and the team password.</p>
        <label>Work email<input type="email" autoComplete="email" value={email} onChange={(e) => setEmail(e.target.value)} required /></label>
        <label>Password<input type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} required /></label>
        {error && <p className="login-error" role="alert">{error}</p>}
        <button className="primary" type="submit" disabled={busy}>{busy ? 'Signing in…' : 'Sign in'}</button>
      </form>
    </div>
  )
}

// ------------------------------------------------------------------ the public demo's front door
const DEMO_KEY = 'jp_demo_entered'              // per browser session: a refresh keeps you in the demo
export const demoEntered = () => { try { return sessionStorage.getItem(DEMO_KEY) === '1' } catch { return false } }
export const setDemoEntered = (on: boolean) => {
  try { if (on) sessionStorage.setItem(DEMO_KEY, '1'); else sessionStorage.removeItem(DEMO_KEY) } catch { /* blocked storage */ }
}

/** Arriving from the sign-in page's "Try the live demo" button (?enter=1): go straight in, and tidy the address. */
export function arrivedFromSignIn(): boolean {
  const url = new URL(window.location.href)
  if (url.searchParams.get('enter') !== '1') return false
  url.searchParams.delete('enter')
  window.history.replaceState(null, '', url.pathname + url.search + url.hash)
  return true
}

/** Page-level navigation (one object, so tests can watch it). */
export const nav = {
  replace: (url: string) => window.location.replace(url),
  assign: (url: string) => window.location.assign(url),
}
