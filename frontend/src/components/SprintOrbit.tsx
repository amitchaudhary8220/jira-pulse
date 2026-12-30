import { useEffect, useMemo, useRef, useState } from 'react'

// The space header: the sprint as a planet, each workflow stage as an orbit, each ticket as a light on its orbit.
// Now and then a ticket hops out to the next orbit with a comet tail, the way work moves through the workflow.
// The ring around the planet fills with the sprint's progress. Real counts from Jira; the motion is decoration.
// Pointing at an orbit (or its legend row) lights it up and says what it is; the scene slows down meanwhile.

export type OrbitStage = { status: string; count: number }

const COLORS = ['#94a3b8', '#60a5fa', '#a78bfa', '#f472b6', '#fbbf24', '#34d399', '#22d3ee', '#fb923c', '#c084fc', '#4ade80']
const MAX_DOTS = 26          // per orbit: past this, one light stands for several tickets
const reduceMotion = () => typeof window !== 'undefined' && !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

type Dot = { ring: number; a: number; speed: number; size: number }
type Hop = { from: number; a0: number; a1: number; t0: number }
type Geo = { cx: number; cy: number; R: number; tilt: number; rx: (i: number) => number; ry: (i: number) => number } | null
const PLANET = -2   // hover target: the planet itself

export function SprintOrbit({ stages, done, total, center, caption }: {
  stages: OrbitStage[]; done: number; total: number; center: string; caption: string
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const shown = stages   // every stage gets an orbit, even at 0: the workflow keeps its shape
  const colorOf = (i: number) => (/^done/i.test(shown[i]?.status ?? '') ? '#4ade80' : COLORS[i % COLORS.length])
  const progress = total > 0 ? Math.min(1, done / total) : 0
  const key = JSON.stringify([shown, progress, center])
  const [hover, setHover] = useState<{ i: number; x: number; y: number; flip?: boolean } | null>(null)
  const hoverRef = useRef(-1)         // read by the drawing loop without restarting it
  const geo = useRef<Geo>(null)       // the last frame's layout, for hit-testing
  const redraw = useRef<() => void>(() => {})
  const point = (i: number, x = 0, y = 0) => {
    hoverRef.current = i
    const w = canvas.current?.clientWidth ?? 0
    setHover(i === -1 ? null : { i, x, y, flip: x > w - 190 })   // near the right edge the tooltip opens to the left
    redraw.current()
  }

  // the stars and shooting stars are plain HTML; built once
  const stars = useMemo(() => Array.from({ length: 90 }, (_, i) => {
    const r = (n: number) => { const x = Math.sin(i * 9301 + n * 49297) * 233280; return x - Math.floor(x) }
    const size = r(1) < 0.1 ? 2.2 : r(2) < 0.45 ? 1.5 : 1
    return { left: r(3) * 100, top: r(4) * 100, size, d: 2.5 + r(5) * 4, delay: r(6) * 6 }
  }), [])

  useEffect(() => {
    const c = canvas.current
    const g = c?.getContext?.('2d')
    if (!c || !g) return
    const rings = shown.length
    const dots: Dot[] = []
    shown.forEach((s, ring) => {
      const n = Math.min(MAX_DOTS, s.count)
      for (let k = 0; k < n; k++) dots.push({ ring, a: (k / n) * Math.PI * 2 + ring * 0.7, speed: 0.00022 / (1 + ring * 0.35), size: s.count > MAX_DOTS ? 2.4 : 1.9 })
    })
    // a planet of dots: points on a sphere where a smooth pattern says "land"
    const land: number[] = []
    for (let i = 0; i < 900; i++) {
      const y = 1 - (i / 899) * 2, r = Math.sqrt(1 - y * y), th = i * 2.399963
      const x = Math.cos(th) * r, z = Math.sin(th) * r
      if (Math.sin(x * 3.1 + y * 1.7) + Math.cos(z * 2.6 - y * 2.2) + Math.sin(y * 4.4) > 0.55) land.push(x, y, z)
    }
    const hops: Hop[] = []
    let W = 0, H = 0, raf = 0, last = 0, nextHop = 0, running = true, clock = 0
    const dpr = Math.min(2, window.devicePixelRatio || 1)

    const draw = (now: number) => {
      const hv = hoverRef.current
      const w = c.clientWidth, h = c.clientHeight
      if (!w || !h) return
      if (w !== W || h !== H) { W = w; H = h; c.width = w * dpr; c.height = h * dpr }
      g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H)
      const cx = W * 0.56, cy = H * 0.52
      const R = Math.min(W * 0.11, H * 0.2)
      const outer = Math.min(W * 0.44, (H * 0.44) / 0.4)
      const rx = (i: number) => (rings <= 1 ? R * 2.2 : R * 1.75 + ((outer - R * 1.75) * i) / (rings - 1))
      const ry = (i: number) => rx(i) * 0.4
      const at = (ring: number, a: number) => [cx + Math.cos(a) * rx(ring), cy + Math.sin(a) * ry(ring), Math.sin(a)] as const
      const tilt = -0.12
      geo.current = { cx, cy, R, tilt, rx, ry }
      const dim = (i: number) => hv >= 0 && i !== hv
      g.save(); g.translate(cx, cy); g.rotate(tilt); g.translate(-cx, -cy)

      const orbit = (i: number, front: boolean) => {
        g.beginPath()
        g.ellipse(cx, cy, rx(i), ry(i), 0, front ? 0 : Math.PI, front ? Math.PI : Math.PI * 2)
        const on = hv === i
        g.strokeStyle = colorOf(i) + (on ? (front ? 'ee' : '88') : dim(i) ? (front ? '22' : '12') : (front ? '55' : '2a'))
        g.lineWidth = on ? 2.4 : 1
        if (on && front) { g.shadowColor = colorOf(i); g.shadowBlur = 10 }
        g.stroke(); g.shadowBlur = 0
      }
      const lights = (front: boolean) => {
        for (const d of dots) {
          const a = d.a + now * d.speed
          const [x, y, z] = at(d.ring, a)
          if ((z >= 0) !== front) continue
          const col = colorOf(d.ring)
          g.globalAlpha = (front ? 1 : 0.45) * (dim(d.ring) ? 0.28 : 1)
          g.fillStyle = col; g.shadowColor = col; g.shadowBlur = front ? (hv === d.ring ? 14 : 8) : 0
          g.beginPath(); g.arc(x, y, d.size * (front ? 1 : 0.8) * (hv === d.ring ? 1.3 : 1), 0, 7); g.fill()
        }
        g.shadowBlur = 0; g.globalAlpha = 1
      }
      for (let i = 0; i < rings; i++) orbit(i, false)
      lights(false)

      // the planet: glow, sphere, slowly turning dots, rim
      let grad = g.createRadialGradient(cx, cy, R * 0.9, cx, cy, R * 1.9)
      grad.addColorStop(0, 'rgba(96,140,255,.35)'); grad.addColorStop(1, 'rgba(96,140,255,0)')
      g.fillStyle = grad; g.beginPath(); g.arc(cx, cy, R * 1.9, 0, 7); g.fill()
      grad = g.createRadialGradient(cx - R * 0.35, cy - R * 0.4, R * 0.1, cx, cy, R)
      grad.addColorStop(0, '#2a4db0'); grad.addColorStop(0.65, '#0e2160'); grad.addColorStop(1, '#071233')
      g.fillStyle = grad; g.beginPath(); g.arc(cx, cy, R, 0, 7); g.fill()
      const rot = now * 0.00012, cr = Math.cos(rot), sr = Math.sin(rot)
      g.fillStyle = '#9cc8ff'
      for (let i = 0; i < land.length; i += 3) {
        const x = land[i] * cr + land[i + 2] * sr, z = land[i + 2] * cr - land[i] * sr, y = land[i + 1]
        if (z <= 0) continue
        g.globalAlpha = 0.2 + 0.8 * z
        const s = 0.8 + 1.4 * z
        g.fillRect(cx + x * R - s / 2, cy - y * R - s / 2, s, s)
      }
      g.globalAlpha = 1
      g.strokeStyle = hv === PLANET ? 'rgba(191,219,254,.95)' : 'rgba(147,197,253,.4)'; g.lineWidth = hv === PLANET ? 2 : 1.2
      g.beginPath(); g.arc(cx, cy, R, 0, 7); g.stroke()

      // the progress ring around the planet: the full track, then the part that is done
      const prx = R * 1.38, pry = prx * 0.32
      g.lineCap = 'round'
      g.lineWidth = 3; g.strokeStyle = 'rgba(255,255,255,.12)'
      g.beginPath(); g.ellipse(cx, cy, prx, pry, 0, 0, Math.PI * 2); g.stroke()
      if (progress > 0) {
        const pg = g.createLinearGradient(cx - prx, cy, cx + prx, cy)
        pg.addColorStop(0, '#34d399'); pg.addColorStop(1, '#a7f3d0')
        g.lineWidth = 3.5; g.strokeStyle = pg; g.shadowColor = '#34d399'; g.shadowBlur = 10
        g.beginPath(); g.ellipse(cx, cy, prx, pry, 0, Math.PI / 2, Math.PI / 2 + progress * Math.PI * 2); g.stroke()
        g.shadowBlur = 0
      }
      g.lineCap = 'butt'

      for (let i = 0; i < rings; i++) orbit(i, true)
      lights(true)

      // a ticket hopping out to the next stage: comet head, fading tail, a ripple where it lands
      const sources = shown.map((s, i) => (s.count > 0 && i < rings - 1 ? i : -1)).filter((i) => i >= 0)
      if (sources.length && now > nextHop && !reduceMotion()) {
        const from = sources[Math.floor(Math.random() * sources.length)]
        const a0 = Math.random() * Math.PI * 2
        hops.push({ from, a0, a1: a0 + 0.9 + Math.random() * 0.6, t0: now })
        nextHop = now + 1300 + Math.random() * 1500
      }
      for (let k = hops.length - 1; k >= 0; k--) {
        const hp = hops[k], t = (now - hp.t0) / 1500
        if (t > 1.5) { hops.splice(k, 1); continue }
        const pos = (u: number) => {
          const e = u < 0.5 ? 2 * u * u : 1 - (-2 * u + 2) ** 2 / 2
          const a = hp.a0 + (hp.a1 - hp.a0) * e
          const r1 = rx(hp.from) + (rx(hp.from + 1) - rx(hp.from)) * e
          const lift = Math.sin(Math.PI * e) * 22
          return [cx + Math.cos(a) * r1, cy + Math.sin(a) * r1 * 0.4 - lift] as const
        }
        const col = colorOf(hp.from + 1)
        if (t <= 1) {
          for (let s = 0; s < 14; s++) {
            const u = Math.max(0, t - s * 0.025)
            const [x, y] = pos(u)
            g.globalAlpha = (1 - s / 14) * 0.85; g.fillStyle = s ? col : '#fff'
            g.beginPath(); g.arc(x, y, s ? 2.2 - s * 0.12 : 2.8, 0, 7); g.fill()
          }
          g.globalAlpha = 1
        } else {
          const [x, y] = pos(1), u = (t - 1) / 0.5
          g.globalAlpha = 1 - u; g.strokeStyle = col; g.lineWidth = 1.4
          g.beginPath(); g.ellipse(x, y, 3 + u * 14, (3 + u * 14) * 0.45, 0, 0, 7); g.stroke(); g.globalAlpha = 1
        }
      }
      g.restore()

      // the planet's name and the progress, under it
      g.textAlign = 'center'
      g.fillStyle = '#e6ecff'; g.font = '600 13px Inter, system-ui, sans-serif'
      g.fillText(center, cx, cy + R + pry + 22)
      g.fillStyle = '#8fa0cc'; g.font = '12px Inter, system-ui, sans-serif'
      g.fillText(total > 0 ? `${Math.round(progress * 100)}% done · ${done} of ${total}` : 'No tickets in this sprint yet', cx, cy + R + pry + 39)
    }

    const loop = (now: number) => {
      if (!running) return
      if (now - last > 30) {   // ~30 frames a second is plenty, and kinder to laptops
        clock += Math.min(100, now - last) * (hoverRef.current === -1 ? 1 : 0.12)   // slow down while pointing, so the orbit stays put
        last = now; draw(clock)
      }
      raf = requestAnimationFrame(loop)
    }
    redraw.current = () => { if (reduceMotion() || !running) draw(clock) }
    if (reduceMotion()) draw(0)
    else raf = requestAnimationFrame(loop)
    // stop drawing while the header is off screen or the tab is hidden
    const io = typeof IntersectionObserver !== 'undefined'
      ? new IntersectionObserver(([e]) => {
        const on = e.isIntersecting && !reduceMotion()
        if (on && !running) { running = true; raf = requestAnimationFrame(loop) }
        if (!on) { running = false; cancelAnimationFrame(raf) }
      }) : null
    io?.observe(c)
    const onResize = () => { if (reduceMotion()) draw(0) }
    window.addEventListener('resize', onResize)
    return () => { running = false; redraw.current = () => {}; cancelAnimationFrame(raf); io?.disconnect(); window.removeEventListener('resize', onResize) }
  }, [key])  // eslint-disable-line react-hooks/exhaustive-deps

  // which orbit is under the pointer? undo the tilt, then the nearest ellipse within a few pixels
  const hit = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const gm = geo.current
    if (!gm || !shown.length) return -1
    const r = e.currentTarget.getBoundingClientRect()
    let dx = e.clientX - r.left - gm.cx, dy = e.clientY - r.top - gm.cy
    const ct = Math.cos(-gm.tilt), st = Math.sin(-gm.tilt);
    [dx, dy] = [dx * ct - dy * st, dx * st + dy * ct]
    let best = -1, bestD = Infinity
    shown.forEach((_, i) => {
      const a = gm.rx(i), b = gm.ry(i), d = Math.hypot(dx / a, dy / b)
      const t = Math.atan2(dy / b, dx / a), local = Math.hypot(a * Math.cos(t), b * Math.sin(t))
      const px = Math.abs(d - 1) * local
      if (px < bestD) { bestD = px; best = i }
    })
    const onPlanet = Math.hypot(dx, dy) < gm.R
    // an orbit's front half passes in front of the planet, its back half behind it
    if (bestD < 9 && (!onPlanet || dy > 0)) return best
    return onPlanet ? PLANET : -1
  }
  const onMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const i = hit(e), r = e.currentTarget.getBoundingClientRect()
    if (i === -1) { if (hoverRef.current !== -1) point(-1); return }
    point(i, e.clientX - r.left, e.clientY - r.top)
  }
  const pct = (n: number) => (total > 0 ? Math.round((n / total) * 100) : 0)
  const tip = (i: number) => {
    if (i === PLANET) return { title: center, line: total > 0 ? `${pct(done)}% done · ${done} of ${total} tickets` : 'No tickets in this sprint yet', color: '#93c5fd' }
    const s = shown[i]
    if (!s) return null
    const n = `${s.count} ticket${s.count === 1 ? '' : 's'}`
    return { title: s.status, line: /^done/i.test(s.status) ? `${s.count} of ${total} · ${pct(s.count)}% of the sprint` : s.count ? `${n} · ${pct(s.count)}% of the sprint` : 'Nothing here right now', color: colorOf(i) }
  }
  const t = hover ? tip(hover.i) : null

  return (
    <div className="orbit-art">
      <div className="orbit-sky" aria-hidden="true">
        {stars.map((s, i) => (
          <i key={i} style={{ left: `${s.left}%`, top: `${s.top}%`, width: s.size, height: s.size, ['--d' as string]: `${s.d.toFixed(1)}s`, ['--delay' as string]: `-${s.delay.toFixed(1)}s` }} />
        ))}
      </div>
      <i className="orbit-shoot" aria-hidden="true" /><i className="orbit-shoot s2" aria-hidden="true" />
      <canvas ref={canvas} className="orbit-canvas" role="img" aria-label={caption}
        onPointerMove={onMove} onPointerDown={onMove} onPointerLeave={() => point(-1)} />
      {t && hover && hover.x > 0 && (
        <div className={'orbit-tip' + (hover.flip ? ' flip' : '')} style={{ left: hover.x, top: hover.y, ['--c' as string]: t.color }} role="status">
          <b>{t.title}</b><span>{t.line}</span>
        </div>
      )}
      <svg className="orbit-astro" viewBox="0 0 80 84" aria-hidden="true">
        <defs><linearGradient id="orbitVisor" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#60a5fa" /><stop offset="1" stopColor="#312e81" /></linearGradient></defs>
        <rect x="17" y="30" width="34" height="28" rx="9" fill="#aab6d8" />
        <rect x="5" y="33" width="20" height="9" rx="4.5" fill="#e8eefc" transform="rotate(-32 15 37)" />
        <rect x="44" y="36" width="20" height="9" rx="4.5" fill="#e8eefc" transform="rotate(24 54 40)" />
        <rect x="21" y="32" width="30" height="30" rx="11" fill="#f1f5ff" />
        <rect x="22" y="56" width="10" height="18" rx="5" fill="#e8eefc" transform="rotate(10 27 60)" />
        <rect x="38" y="56" width="10" height="18" rx="5" fill="#e8eefc" transform="rotate(-14 43 60)" />
        <rect x="29" y="42" width="14" height="8" rx="2.5" fill="#2a78d6" /><circle cx="33" cy="46" r="1.4" fill="#a5f3fc" /><circle cx="38.5" cy="46" r="1.4" fill="#86efac" />
        <circle cx="36" cy="22" r="16" fill="#f8faff" />
        <rect x="25" y="15" width="23" height="14" rx="7" fill="url(#orbitVisor)" />
        <path d="M29 19q3-2.5 8-2" stroke="#fff" strokeWidth="2" strokeLinecap="round" fill="none" opacity=".75" />
        {/* a ticket card in hand */}
        <g transform="rotate(12 66 50)">
          <rect x="57" y="42" width="20" height="15" rx="2.5" fill="#f8faff" />
          <rect x="57" y="42" width="3" height="15" rx="1.5" fill="#2a78d6" />
          <rect x="62" y="46" width="11" height="2" rx="1" fill="#94a3b8" /><rect x="62" y="50.5" width="7" height="2" rx="1" fill="#cbd5e1" />
          <path d="M70 52.5l1.6 1.6 3-3.4" stroke="#16a34a" strokeWidth="1.6" fill="none" strokeLinecap="round" />
        </g>
      </svg>
      <ul className="orbit-legend">
        {shown.slice(0, 10).map((s, i) => (
          <li key={s.status} className={hover ? (hover.i === i ? 'on' : 'dim') : undefined}
            onPointerEnter={() => point(i)} onPointerLeave={() => point(-1)}>
            <i style={{ background: colorOf(i) }} />{s.status} <b>{s.count}</b>
          </li>
        ))}
        {shown.length > 10 && <li className="muted-li">+{shown.length - 10} more stages</li>}
        {!shown.length && <li className="muted-li">Reading Jira…</li>}
      </ul>
    </div>
  )
}
