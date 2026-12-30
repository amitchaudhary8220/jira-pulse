import { useEffect, useState } from 'react'
import { getMyDashboard, getMyOlderSprints, type DrillRequest, type Issue, type MyDashboard as Data, type MySprint, type TimeRow } from '../api'
import { Card } from './ui'

// "My dashboard": everything about the signed-in person's own work. Team-wide views are on the admin dashboard.
const STAGES: [string, string][] = [['being_worked_on', 'Being worked on'], ['not_started', 'Not started'], ['waiting_for_release', 'Waiting for release']]
const h = (hours: number) => {
  const mins = Math.round(hours * 60)
  const H = Math.floor(mins / 60), M = mins % 60
  return H && M ? `${H}h ${M}m` : H ? `${H}h` : `${M ? M + 'm' : '0h'}`
}
const show = (v: number | null | undefined, suffix = '') => (v === null || v === undefined ? '—' : `${v}${suffix}`)
const weekday = (iso: string) => new Date(iso + 'T00:00:00').toLocaleDateString(undefined, { weekday: 'short' })

function IssueList({ issues, empty }: { issues: Issue[]; empty: string }) {
  if (!issues.length) return <p className="muted small">{empty}</p>
  return (
    <ul className="my-issues">
      {issues.map((i) => (
        <li key={i.key}>
          <a href={i.url} target="_blank" rel="noreferrer"><span className="sheet-key">{i.key}</span></a>
          <span className="my-issue-title">{i.summary}</span>
          <span className="muted small">{i.status}</span>
        </li>
      ))}
    </ul>
  )
}

/** A number that opens the list of tickets behind it (in the same list panel the team dashboard uses). */
function Num({ value, label, onClick, action = 'Show the tickets' }: {
  value: string | number; label: string; onClick?: () => void; action?: string
}) {
  if (!onClick || value === 0 || value === '0' || value === '—') return <div><strong>{value}</strong><span>{label}</span></div>
  return <button type="button" className="my-num" onClick={onClick} aria-label={`${label}: ${value}. ${action}`}><strong>{value}</strong><span>{label}</span></button>
}
const fmtSprintDates = (s: MySprint) => [s.start, s.end].map((d) => (d ? new Date(d).toLocaleDateString(undefined, { day: 'numeric', month: 'short' }) : '?')).join(' – ')

/** " · updated 40 s ago" from an ISO time (empty when unknown). */
export function ago(iso: string | null | undefined, now: number): string {
  const t = iso ? Date.parse(iso) : NaN
  if (Number.isNaN(t)) return ''
  const s = Math.max(0, Math.round((now - t) / 1000))
  return s < 10 ? ' · updated just now' : s < 60 ? ` · updated ${s} s ago` : ` · updated ${Math.round(s / 60)} min ago`
}

export function MyDashboard({ me, refreshKey, ask, openTimeLog, drill, onData }: {
  me: string; refreshKey: number; ask: (q: string) => void; openTimeLog: () => void; drill: (r: DrillRequest) => void
  onData?: (d: Data) => void   // the page header's space scene shows the same numbers
}) {
  const open = (kind: DrillRequest['kind'], params: Record<string, string | number | null> = {}) => drill({ kind, params: { ...params, me } })
  const [d, setD] = useState<Data | null>(null)
  const [error, setError] = useState('')
  // "Show older sprints": 6 more per click, appended under the newest 6 that come with the dashboard
  const [older, setOlder] = useState<MySprint[]>([])
  const [olderMore, setOlderMore] = useState<boolean | null>(null)
  const [olderBusy, setOlderBusy] = useState(false)
  const [olderError, setOlderError] = useState('')
  useEffect(() => {
    setError(''); setOlder([]); setOlderMore(null); setOlderError('')
    // refreshKey > 0 = the Refresh button was clicked: ask the server to re-read Jira, not its cache
    getMyDashboard(me, refreshKey > 0).then((x) => { setD(x); onData?.(x) }).catch((e: Error) => setError(e.message))
  }, [me, refreshKey])
  // Stay current while the page is open: re-fetch quietly every minute (and on coming back to the tab). The server
  // cache is 1 minute and is cleared as soon as Jira reports a change to one of your tickets.
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const quiet = () => { if (document.visibilityState === 'visible') getMyDashboard(me).then((x) => { setD(x); onData?.(x) }).catch(() => {}) }
    const fetchId = setInterval(quiet, 60_000)
    const clockId = setInterval(() => setNow(Date.now()), 15_000)
    document.addEventListener('visibilitychange', quiet)
    return () => { clearInterval(fetchId); clearInterval(clockId); document.removeEventListener('visibilitychange', quiet) }
  }, [me])
  const loadOlder = () => {
    setOlderBusy(true); setOlderError('')
    getMyOlderSprints(me, (d?.sprints?.length ?? 0) + older.length)
      .then((r) => { setOlder((o) => [...o, ...r.sprints]); setOlderMore(r.more) })
      .catch((e: Error) => setOlderError(e.message))
      .finally(() => setOlderBusy(false))
  }

  if (error) return <div className="banner span-3">{error}</div>
  if (!d) return <><div className="kpis">{[0, 1, 2, 3].map((i) => <div key={i} className="skeleton" style={{ height: 140 }} />)}</div>
    <div className="skeleton span-2" style={{ height: 300 }} /><div className="skeleton" style={{ height: 300 }} /></>
  if (!d.linked) return <div className="banner span-3">{d.note}</div>

  const need = d.week?.required_hours_per_day ?? 5
  const t = d.today_row
  const ws = d.week?.summary
  const workdays = (d.week?.rows ?? []).filter((r) => !r.weekend)
  const last = d.last_30_days

  return (
    <>
      <div className="kpis">
        <button type="button" className="kpi" onClick={openTimeLog} aria-label="Today's logged time: open the time log">
          <span className="kpi-label">Logged today</span>
          <span className="kpi-value">{t ? h(t.logged_hours) : '0h'}{t && !t.weekend && <small>/ {h(need)}</small>}</span>
          <span className="kpi-viz">{t && !t.weekend && <span className="meter"><i style={{ width: `${Math.min(100, (t.logged_hours / need) * 100)}%` }} /></span>}</span>
          <span className="kpi-foot">{!t ? '' : t.weekend ? 'Weekend · off' : t.status === 'met' ? `Done for today${t.extra ? ` · +${h(t.extra)}` : ''}` : `${h(t.short_by)} to go`}</span>
        </button>
        <button type="button" className="kpi" onClick={openTimeLog} aria-label="This week's logged time: open the time log">
          <span className="kpi-label">This week</span>
          <span className="kpi-value">{h(ws?.logged_hours ?? 0)}{ws && ws.required_hours > 0 && <small>/ {h(ws.required_hours)}</small>}</span>
          <span className="kpi-viz" />
          <span className="kpi-foot">{!ws ? '' : ws.working_days === 0 ? `Week just started${ws.today_in_progress ? ' · today in progress' : ''}`
            : `${ws.days_met} of ${ws.working_days} finished ${ws.working_days === 1 ? 'day' : 'days'} at ${h(need)}+${ws.today_in_progress ? ' · today in progress' : ''}`}</span>
        </button>
        <button type="button" className="kpi" onClick={() => open('me_open')} aria-label="My open work: show the tickets">
          <span className="kpi-label">My open work</span>
          <span className="kpi-value">{d.right_now?.total ?? 0}</span>
          <span className="kpi-viz" />
          <span className="kpi-foot">{STAGES.map(([k, l]) => `${d.right_now?.by_stage[k] ?? 0} ${l.toLowerCase()}`).join(' · ')}</span>
        </button>
        <button type="button" className="kpi" onClick={() => open('me_bugs_open')} aria-label="My open bugs: show the tickets">
          <span className="kpi-label">My open bugs</span>
          <span className="kpi-value">{d.bugs?.total ?? 0}</span>
          <span className="kpi-viz" />
          <span className="kpi-foot">{d.bugs?.by_stage.being_worked_on ?? 0} being worked on · {d.bugs?.by_stage.not_started ?? 0} not started</span>
        </button>
      </div>

      <Card className="span-2" title="What I'm working on" subtitle={`${d.right_now?.total ?? 0} assigned, not finished · newest activity first${ago(d.as_of, now)}`}>
        <IssueList issues={d.right_now?.issues ?? []} empty="Nothing assigned right now." />
        <div className="chips-list my-ask">
          <button type="button" className="chip chip-ask" onClick={() => ask('What do I have to do?')}>✦ What do I have to do?</button>
          <button type="button" className="chip chip-ask" onClick={() => ask('Which of my tickets are waiting for review or QA?')}>✦ What's waiting on others?</button>
        </div>
      </Card>

      <Card title="My week" subtitle={`${h(need)} a day, Monday to Friday`}>
        <div className="my-week">
          {workdays.map((r: TimeRow) => (
            <button key={r.date} type="button" className={`my-day ${r.status} ${r.date === d.today ? 'today' : ''}`} onClick={openTimeLog}
              aria-label={`${weekday(r.date)}: ${h(r.logged_hours)} logged${r.status === 'short' ? `, ${h(r.short_by)} short` : ''}`}>
              <span className="my-day-name">{weekday(r.date)}</span>
              <span className="my-day-hours">{h(r.logged_hours)}</span>
            </button>
          ))}
          {Array.from({ length: Math.max(0, 5 - workdays.length) }, (_, i) => <span key={`f${i}`} className="my-day future" aria-hidden />)}
        </div>
        <button type="button" className="chip" onClick={openTimeLog}>Open time log →</button>
      </Card>

      <Card title="This sprint" subtitle="Tickets assigned to me in the open sprint">
        <div className="my-stats">
          <Num value={d.sprint?.assigned ?? 0} label="assigned" onClick={() => open('me_current_sprint')} />
          <Num value={d.sprint?.done ?? 0} label="done" onClick={() => open('me_current_sprint', { state: 'done' })} />
          <Num value={d.sprint?.not_done ?? 0} label="not done yet" onClick={() => open('me_current_sprint', { state: 'not_done' })} />
        </div>
      </Card>

      <Card title="My last 30 days"
        subtitle={d.time_30 ? `Required ${h(d.time_30.required_hours_per_day)} per working day · ${d.time_30.days_met} of ${d.time_30.working_days} days met · ${h(d.time_30.short_hours)} short` : 'From live Jira'}>
        <div className="my-stats">
          <Num value={show(last?.finished)} label="finished" onClick={() => open('me_finished_30d')} />
          <Num value={show(last?.bugs_fixed)} label="bugs fixed" onClick={() => open('me_bugs_fixed_30d')} />
          <Num value={h(d.time_30?.logged_hours ?? last?.hours_logged ?? 0)}
            label={d.time_30 ? `logged of ${h(d.time_30.required_hours)} required` : 'logged'} onClick={openTimeLog} action="Open the time log" />
          <div><strong>{show(last?.worklog_quality_pct, '%')}</strong><span>worklogs described</span></div>
          <div><strong>{show(last?.title_standard_pct, '%')}</strong><span>titles on standard</span></div>
          <Num value={show(last?.tickets_created)} label="tickets created" onClick={() => open('me_created_30d')} />
        </div>
      </Card>

      <Card title="My projects" subtitle="Where I'm on a ticket (assignee, reporter, logged time or associated) · last 90 days">
        {(d.projects ?? []).length ? (
          <ul className="my-projects">
            {d.projects!.map((pr) => (
              <li key={pr.key}>
                <button type="button" className="my-project" onClick={() => open('me_project', { project: pr.key })}
                  aria-label={`${pr.name} (${pr.key}): ${pr.tickets} tickets. Show them`}>
                  <span><b>{pr.key}</b> {pr.name}</span><span className="muted small">{pr.tickets} tickets{pr.assigned_open ? ` · ${pr.assigned_open} assigned to me, open` : ''}</span>
                </button>
              </li>
            ))}
          </ul>
        ) : <p className="muted small">You're not on any ticket updated in the last 90 days.</p>}
      </Card>

      <Card title="My open bugs" subtitle={`${d.bugs?.total ?? 0} assigned, not finished`}>
        <IssueList issues={d.bugs?.issues ?? []} empty="No open bugs assigned to you. 🎉" />
      </Card>

      <Card title="Recently updated" subtitle="My tickets, newest first">
        <IssueList issues={d.recent ?? []} empty="No recent tickets." />
      </Card>

      <Card title="Features I work on most" subtitle="Last 90 days">
        {(d.top_features ?? []).length
          ? <div className="chips-list">{d.top_features!.map((f) => (
              <button type="button" key={f.name} className="person-chip" onClick={() => open('me_feature', { feature: f.name })}
                aria-label={`${f.name}: ${f.issues} tickets. Show them`}>{f.name} · {f.issues}</button>))}</div>
          : <p className="muted small">No component on your recent tickets.</p>}
      </Card>


      <Card className="span-3" title="My sprint deliveries"
        subtitle="Main tickets that were mine at any point in the sprint, also when later handed over (e.g. to QA) · delivered = released by the sprint's end · dropped = closed as Invalid / Declined / Won't do, left out of Delivered % · tickets closed before a sprint began don't count in it">
        {[...(d.sprints ?? []), ...older].length ? (<>
          <div className="table-wrap">
            <table className="my-sprints">
              <thead><tr><th>Sprint</th><th>Mine</th><th>Handed over</th><th>Delivered</th><th>Done after sprint</th><th>Dev complete</th><th>In progress</th><th>Not started</th><th>Dropped</th><th>Sub-tasks released</th><th>Delivered %</th></tr></thead>
              <tbody>
                {[...(d.sprints ?? []), ...older].map((sp) => {
                  const cell = (n: number, outcome: string, label: string) => (n
                    ? <button type="button" className="link-btn" onClick={() => open('me_sprint', { sprint: sp.sprint, outcome })}
                        aria-label={`${sp.sprint}: ${n} ${label}. Show them`}>{n}</button>
                    : <span className="muted">0</span>)
                  return (
                    <tr key={sp.sprint}>
                      <td><button type="button" className="link-btn my-sprint-name" onClick={() => open('me_sprint', { sprint: sp.sprint })}
                        aria-label={`${sp.sprint}: show all my tickets in this sprint`}>{sp.sprint}</button>
                        {!sp.ended && <span className="my-live"> running</span>}<br /><small className="muted">{fmtSprintDates(sp)}</small></td>
                      <td>{cell(sp.assigned, '', 'assigned')}</td>
                      <td>{cell(sp.handed_over ?? 0, 'handed_over', 'handed over')}</td>
                      <td>{cell(sp.released, 'released', 'delivered')}</td>
                      <td>{cell(sp.done_after, 'done_after', 'done after the sprint')}</td>
                      <td>{cell(sp.dev_complete, 'dev_complete', 'dev complete')}</td>
                      <td>{cell(sp.in_progress, 'in_progress', 'in progress')}</td>
                      <td>{cell(sp.not_started, 'not_started', 'not started')}</td>
                      <td>{cell(sp.dropped ?? 0, 'dropped', 'dropped (closed as Invalid, Declined, Won\'t do)')}</td>
                      <td>{cell(sp.subtasks_done, 'subtasks', 'sub-tasks released')}</td>
                      <td className="my-pct">{sp.delivered_pct === null ? <span className="muted">—</span> : (
                        <><span className="my-pct-bar" aria-hidden><i style={{ width: `${sp.delivered_pct}%` }} /></span>{sp.delivered_pct}%</>)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          {(olderMore ?? d.sprints_more) && (
            <button type="button" className="copy-btn my-older" onClick={loadOlder} disabled={olderBusy}>
              {olderBusy ? 'Loading older sprints…' : 'Show older sprints'}</button>)}
          {olderError && <p className="muted small" role="alert">{olderError}</p>}
        </>) : <p className="muted small">No sprints found.</p>}
      </Card>
    </>
  )
}
