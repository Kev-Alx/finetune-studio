import { useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { Activity, ArrowUpRight, Box, Clock3, History, Square, Workflow } from 'lucide-react';
import { api, useResource } from './api';
import { CopyButton, Crumbs, Dialog, Lane, Loading, Notice, PageTitle, RunTable, Status, jobTitle } from './ui';

const metricNames = { accuracy: 'Accuracy', macro_f1: 'Macro F1', mae: 'Mean absolute error', rmse: 'Root mean squared error',
  token_f1: 'Token F1', exact_match: 'Exact match', sacrebleu: 'sacreBLEU', rouge_l: 'ROUGE-L',
  completion_loss: 'Completion loss', reference_coverage: 'Reference coverage', format_match: 'Format match' };

function metricValue(name, value) {
  if (typeof value !== 'number') return '—';
  if (['accuracy', 'exact_match', 'format_match', 'reference_coverage'].includes(name)) return (value * 100).toFixed(1) + '%';
  return value.toFixed(name === 'sacrebleu' ? 2 : 3);
}

const display = (value) => value == null ? '—' : typeof value === 'object' ? JSON.stringify(value) : String(value);

function Evaluation({ model }) {
  const data = model.metadata;
  return <>
    <section className="stack-section">
      <header className="section-header"><div><h2>Evaluation</h2><p>Held-out test split · baseline: {data.baseline_name.toLowerCase()}</p></div></header>
      <div className="metric-grid">{Object.entries(data.metrics).map(([name, value]) => <article className="metric-card panel" key={name}>
        <span>{metricNames[name] || name}</span><strong>{metricValue(name, value)}</strong>
        <small>Baseline {metricValue(name, data.baseline[name])}</small></article>)}</div>
    </section>
    {!!data.samples?.length && <section className="stack-section">
      <header className="section-header"><div><h2>Held-out examples</h2>{data.task === 'summarization' && <p>Compare each generated summary with its source and reference.</p>}</div></header>
      <div className="table-wrap panel"><table className="sample-table"><thead><tr><th>Input</th><th>Prediction</th><th>Reference</th><th>Baseline</th></tr></thead>
        <tbody>{data.samples.map((sample, i) => <tr key={i}><td>{display(sample.input)}</td><td>{display(sample.prediction)}
          {sample.review?.numbers_absent_from_source.length > 0 && <small className="sample-review">
            Numbers absent from source {sample.review.numbers_absent_from_source.join(', ')}</small>}
          {sample.rubric && <small className="micro muted sample-review">Reference coverage {metricValue('reference_coverage', sample.rubric.reference_coverage)}</small>}
        </td><td>{display(sample.reference)}</td><td>{display(sample.baseline)}</td></tr>)}</tbody>
      </table></div>
    </section>}
    <details className="panel model-details"><summary><Box size={17} /> Model version and provenance</summary>
      <dl className="form-details"><div><dt>Version</dt><dd className="mono wrap">{model.id}</dd></div>
        <div><dt>Base</dt><dd>{data.base.repository}</dd></div>
        {data.base.revision && <div><dt>Base revision</dt><dd className="mono wrap">{data.base.revision}</dd></div>}
        <div><dt>Schema and split</dt><dd>v{data.schema_version} / v{data.split_version} · seed {data.split_seed}</dd></div>
        {data.selected_epoch && <div><dt>Selected checkpoint</dt><dd>Epoch {data.selected_epoch}</dd></div>}
        <div><dt>Runtime</dt><dd>{Object.entries(data.runtime).map(([name, version]) => name + ' ' + version).join(' · ')}</dd></div></dl>
      <h3>Artifact checksums</h3>
      <ul className="artifact-list">{Object.entries(data.checksums).map(([filename, digest]) => <li key={filename}>
        <a className="text-link" href={'/v1/models/' + model.id + '/files/' + filename}>{filename} <ArrowUpRight size={14} /></a>
        <code>{digest}</code>
      </li>)}</ul>
    </details>
  </>;
}

function Publish({ run, task, close }) {
  const [name, setName] = useState('');
  const [device, setDevice] = useState('cpu');
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  const navigate = useNavigate();
  async function publish(event) {
    event.preventDefault();
    setPending(true);
    setError('');
    try {
      const result = await api('/v1/projects/' + run.project_id + '/endpoints', { method: 'POST',
        data: { name, model_version_id: run.model.id, inference_device: device } });
      navigate('/endpoints/' + result.id);
    } catch (failure) {
      setError(failure.message);
      setPending(false);
    }
  }
  return <Dialog title="Publish model" description="Create a private endpoint for this model version." close={close}>
    <form onSubmit={publish}><label className="field">Endpoint name<input autoFocus value={name} maxLength={80} required
      onChange={(event) => setName(event.target.value)} placeholder="e.g. Support routing API" /></label>
      <label className="field">Inference device<select aria-label="Inference device" value={device}
        onChange={(event) => setDevice(event.target.value)} disabled={pending}>
        {task.inference_devices.map((item) => <option key={item} value={item}>{item.toUpperCase()}</option>)}
      </select></label>
      <Notice>{error}</Notice><footer className="dialog-actions"><button className="button" type="button" onClick={close}>Cancel</button>
        <button className="button primary" disabled={pending || !name.trim()}><Workflow size={16} /> {pending ? 'Publishing…' : 'Publish endpoint'}</button></footer>
    </form>
  </Dialog>;
}

export function Runs({ catalog }) {
  const result = useResource('/v1/jobs', 2200);
  return <><PageTitle title="Training runs" description="Track training status, attempts, and evaluation results." />
    <Notice>{result.error}</Notice>{result.data ? <RunTable rows={result.data} catalog={catalog} projectColumn /> : !result.error && <Loading />}</>;
}

export function Run({ catalog }) {
  const { jobId } = useParams();
  const path = '/v1/jobs/' + jobId;
  const result = useResource(path, 1400);
  const [publish, setPublish] = useState(false);
  const [cancel, setCancel] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  const run = result.data;
  if (!run) return result.error ? <Notice>{result.error}</Notice> : <Loading />;
  const active = run.status === 'queued' || run.status === 'running';
  async function stop() {
    setPending(true);
    try {
      await api(path + '/cancel', { method: 'POST' });
      result.refresh();
      setCancel(false);
    } catch (failure) {
      setError(failure.message);
    } finally {
      setPending(false);
    }
  }
  return <>
    <Crumbs items={ [['Projects', '/projects'], [run.project_name, '/projects/' + run.project_id + '?tab=runs'], [jobTitle(run)]] } />
    <PageTitle title={jobTitle(run)} description={catalog[run.task]?.name} icon={<span className="task-icon"><History size={22} /></span>}
      actions={<>{active && <button className="button" onClick={() => setCancel(true)}><Square size={14} /> Cancel run</button>}
        {run.model && <button className="button primary" onClick={() => setPublish(true)}><Workflow size={16} /> Publish model</button>}</>} />
    <Notice>{result.error}</Notice>
    <section className="panel section-panel run-progress">
      <div className="progress-head"><div className="run-state"><Status value={run.status} /><Lane value={run.lane} /></div>
        <div className="run-id"><code>{run.id.slice(0, 16)}…</code><CopyButton value={run.id} label="Copy run ID" /></div></div>
      <div className="progress-caption" role="status"><span>{run.wait_reason || (run.status === 'running' ? 'Attempt ' + run.generation + ' in progress' : 'Run progress')}</span>
        <strong>{Math.round(run.progress * 100)}%</strong></div>
      <progress value={run.progress} max="1" aria-label="Run progress" />
      <Notice type={active ? 'info' : 'error'}>{run.error}</Notice>
    </section>
    {!!run.work?.length && <section className="stack-section panel section-panel">
      <div className="panel-heading"><h2>Distributed candidates</h2>
        <p>Each candidate can retry independently. One final model version is registered for the run.</p></div>
      <ul className="candidate-list">{run.work.map((item) => <li key={item.id}>
        <div><strong>Candidate {item.candidate} · {item.kind === 'score' ? 'Validation score' : 'Fit'}</strong>
          <Status value={item.status} /></div>
        {item.attempts.map((attempt) => <div className="candidate-attempt" key={attempt.number}>
          <span>{attempt.worker} · Attempt {attempt.number}{attempt.error && ' · ' + attempt.error}</span>
          <Status value={attempt.state === 'lost' && attempt.error !== 'Worker lease expired.' ? 'interrupted' : attempt.state} /></div>)}
      </li>)}</ul>
    </section>}
    {run.model && <Evaluation model={run.model} />}
    <section className="stack-section run-history">
      <article className="panel section-panel"><div className="panel-heading"><h2>Activity</h2></div>
        <ol className="timeline">{run.events.map((item, i) => <li key={i}><span className={'timeline-dot ' + item.state} />
          <div><strong>{item.message}</strong><time dateTime={item.at}>{new Date(item.at).toLocaleString()}</time></div></li>)}</ol>
      </article>
      <article className="panel section-panel"><div className="panel-heading"><h2>Attempts</h2></div>
        {!run.attempts.length && <p className="muted"><Clock3 size={15} /> Waiting for the first attempt.</p>}
        {run.attempts.map((attempt) => <div className="attempt" key={attempt.generation}>
          <div><strong>Attempt {attempt.generation}</strong><Status value={attempt.state} /></div>
          {attempt.error && <p>{attempt.error}</p>}
          {attempt.stats && <p>{attempt.stats.seconds.toFixed(1)}s · {Math.round(attempt.stats.peak_rss_mib)} MiB RAM
            {attempt.stats.peak_vram_mib > 0 && ' · ' + Math.round(attempt.stats.peak_vram_mib) + ' MiB VRAM'}</p>}
        </div>)}
        <Link className="text-link" to={'/datasets/' + run.dataset_id}><Activity size={15} /> View input dataset</Link>
      </article>
    </section>
    {publish && <Publish run={run} task={catalog[run.task]} close={() => setPublish(false)} />}
    {cancel && <Dialog title="Cancel run" description="The run will stop and any unfinished candidate work will be canceled."
      close={() => setCancel(false)}><Notice>{error}</Notice><footer className="dialog-actions">
      <button className="button" onClick={() => setCancel(false)}>Keep run</button>
      <button className="button danger" disabled={pending} onClick={stop}>{pending ? 'Canceling…' : 'Cancel run'}</button>
    </footer></Dialog>}
  </>;
}
