import { useEffect, useRef, useState } from 'react';
import { ArrowUpRight, BrainCircuit, Check, ChevronRight, CircleAlert, Clock3, Copy, Database, Image,
  Languages, LoaderCircle, MessageSquare, ScanLine, Table2, Text, TrendingUp, X } from 'lucide-react';
import { Link } from 'react-router-dom';

const taskIcons = {
  llm: BrainCircuit, 'image-classification': Image, 'text-classification': Text, 'question-answering': MessageSquare,
  translation: Languages, summarization: ScanLine, 'text-regression': TrendingUp,
  'tabular-classification': Table2, 'tabular-regression': TrendingUp,
};

export function TaskIcon({ task, size = 18 }) {
  const Icon = taskIcons[task] || Database;
  return <span className={'task-icon ' + task}><Icon size={size} strokeWidth={1.65} aria-hidden="true" /></span>;
}

const statusNames = {
  succeeded: 'Succeeded', failed: 'Failed', invalid: 'Invalid', draft: 'Draft', ready: 'Ready', validating: 'Validating',
  queued: 'Queued', running: 'Running', canceled: 'Canceled', lost: 'Lease expired', interrupted: 'Interrupted', active: 'Active',
  revoked: 'Revoked', online: 'Online', pairing: 'Awaiting pairing', expired: 'Expired', blocked: 'Blocked', draining: 'Draining', offline: 'Offline',
};

export function Status({ value }) {
  return <span className={'status ' + value}><span aria-hidden="true" />{statusNames[value] || value}</span>;
}

export function Lane({ value }) {
  return <span className="lane">{value?.toUpperCase()}</span>;
}

export function Notice({ children, type = 'error' }) {
  if (!children) return null;
  return <div className={'notice ' + type} role={type === 'error' ? 'alert' : 'status'}><CircleAlert size={17} /> <div>{children}</div></div>;
}

export function Loading() {
  return <div className="loading" role="status"><LoaderCircle size={18} className="spin" /> Loading…</div>;
}

export function Empty({ icon: Icon, title, children, action }) {
  return <div className="empty panel"><span className="empty-icon"><Icon size={21} /></span><h3>{title}</h3>
    {children && <p>{children}</p>}{action}</div>;
}

export function Crumbs({ items }) {
  return <nav className="crumbs" aria-label="Page location">
    {items.map(([text, to], i) => <span key={text + i}>
      {i > 0 && <ChevronRight size={13} aria-hidden="true" />}
      {to ? <Link to={to}>{text}</Link> : <span aria-current="page">{text}</span>}
    </span>)}
  </nav>;
}

export function PageTitle({ title, description, actions, icon }) {
  return <header className="page-title">
    <div>{icon && <div className="title-icon">{icon}</div>}<h1>{title}</h1>{description && <p>{description}</p>}</div>
    {actions && <div className="title-actions">{actions}</div>}
  </header>;
}

export function Dialog({ title, description, close, children, wide = false }) {
  const ref = useRef(null);
  useEffect(() => {
    const dialog = ref.current;
    dialog.showModal();
    return () => dialog.close();
  }, []);
  return <dialog ref={ref} className={wide ? 'dialog wide' : 'dialog'} aria-label={title}
    onCancel={(event) => { event.preventDefault(); close(); }}
    onClick={(event) => { if (event.target === event.currentTarget) close(); }}>
    <div className="dialog-inner">
      <header className="dialog-header"><div><h2>{title}</h2>{description && <p>{description}</p>}</div>
        <button className="icon-button" type="button" aria-label="Close dialog" onClick={close}><X size={18} /></button>
      </header>
      {children}
    </div>
  </dialog>;
}

export function CopyButton({ value, label = 'Copy' }) {
  const [status, setStatus] = useState('');
  async function copy() {
    try {
      await navigator.clipboard.writeText(value);
      setStatus('Copied');
    } catch {
      setStatus('Select to copy');
    }
    window.setTimeout(() => setStatus(''), 1700);
  }
  return <button type="button" className="button small" onClick={copy}>{status === 'Copied' ? <Check size={14} /> : <Copy size={14} />}{status || label}</button>;
}

export function TaskCard({ task, onClick }) {
  return <button className="task-card" type="button" onClick={() => onClick(task)}>
    <span className="card-top"><TaskIcon task={task.id} /><ArrowUpRight size={16} className="card-arrow" aria-hidden="true" /></span>
    <span className="task-name">{task.name}</span><span className="task-description">{task.description}</span>
    <span className="card-footer"><span>{task.model}</span><Lane value={task.lane} /></span>
  </button>;
}

export function DateText({ value }) {
  if (!value) return '—';
  const date = new Date(value);
  return <time dateTime={value} title={date.toLocaleString()}>{date.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' })}</time>;
}

export function jobTitle(job) {
  return (job.preset?.name || (job.kind === 'preview' ? 'Preview' : 'Validation')) + (job.kind === 'training' ? ' training' : '');
}

export function RunTable({ rows, catalog, projectColumn = false }) {
  if (!rows.length) return <Empty icon={Clock3} title="No training runs yet">Start a run from a validated dataset.</Empty>;
  return <div className="table-wrap panel"><table><thead><tr><th>Run</th>{projectColumn && <th>Project</th>}<th>Status</th><th>Compute</th><th>Created</th><th><span className="sr-only">Open</span></th></tr></thead><tbody>
    {rows.map((job) => <tr key={job.id}><td><Link className="table-link" to={'/runs/' + job.id}>{jobTitle(job)}</Link>
      <div className="micro muted mono">{job.id.slice(0, 12)}</div></td>
      {projectColumn && <td>{job.project_name || catalog[job.task]?.name}</td>}
      <td><Status value={job.status} /></td><td><Lane value={job.lane} /></td><td><DateText value={job.created_at} /></td>
      <td><Link className="icon-button" aria-label={'Open ' + jobTitle(job)} to={'/runs/' + job.id}><ChevronRight size={16} /></Link></td></tr>)}
  </tbody></table></div>;
}
