import { useEffect, useId, useState } from 'react';
import { Link, useLocation, useNavigate, useParams } from 'react-router-dom';
import {
  ArrowRight, ClipboardCheck, Database, Download, FileText,
  FlaskConical, Play, ShieldAlert, ShieldCheck, UploadCloud, X,
} from 'lucide-react';
import { api, uploadFile, useResource } from './api';
import { Crumbs, Dialog, Lane, Loading, Notice, PageTitle, Status } from './ui';

function Dropzone({ task, onFiles, disabled }) {
  const [over, setOver] = useState(false);
  const id = useId();
  const image = task.id === 'image-classification';
  const formats = task.formats.map((format) => '.' + format).concat(image ? ['.jpg', '.jpeg', '.png'] : []);
  return <div className={'dropzone ' + (over ? 'over' : '')} onDragOver={(event) => { event.preventDefault(); if (!disabled) setOver(true); }}
    onDragLeave={() => setOver(false)} onDrop={(event) => {
      event.preventDefault();
      setOver(false);
      if (!disabled) onFiles(Array.from(event.dataTransfer.files));
    }}>
    <span className="drop-icon"><UploadCloud size={22} /></span>
    <label htmlFor={id}><span>Choose files</span> or drag them here</label>
    <p>{image ? 'JSONL manifest and still JPEG or PNG images' : task.formats.join(' or ').toUpperCase() + ' · up to 8 MB'}</p>
    <input className="sr-only" id={id} type="file" aria-label="Dataset files" accept={formats.join(',')} multiple={image} disabled={disabled}
      onChange={(event) => { onFiles(Array.from(event.target.files)); event.target.value = ''; }} />
  </div>;
}

function FileList({ files, remove, disabled }) {
  if (!files.length) return null;
  return <ul className="file-list">{files.map((file) => <li key={file.id || file.name}><FileText size={16} />
    <span>{file.name}</span><small>{file.size < 1024 ? file.size + ' B' : Math.round(file.size / 1024) + ' KB'}</small>
    {remove && <button className="icon-button" type="button" disabled={disabled} aria-label={'Remove ' + file.name}
      onClick={() => remove(file)}><X size={15} /></button>}</li>)}</ul>;
}

export function AddDataset({ project, task, close }) {
  const [name, setName] = useState('');
  const [files, setFiles] = useState([]);
  const [dataConsent, setDataConsent] = useState(false);
  const [pending, setPending] = useState('');
  const [error, setError] = useState('');
  const navigate = useNavigate();

  async function create(isSample) {
    if (!isSample && !dataConsent) {
      setError('Confirm personal-data consent before uploading dataset files.');
      return;
    }
    setPending(isSample ? 'sample' : 'upload');
    setError('');
    let dataset;
    const path = '/v1/projects/' + project.id + '/datasets';
    try {
      dataset = isSample
        ? await api(path + '/sample', { method: 'POST' })
        : await api(path, { method: 'POST', data: { name: name.trim() || 'Dataset' } });
      await api('/v1/datasets/' + dataset.id + '/consent', {
        method: 'POST',
        data: {
          consent_version: '2026-12-v1',
          consent_accepted: true,
          contains_personal_data: false,
          pii_protection_acknowledged: true,
        },
      });
      if (!isSample) for (const file of files) await uploadFile(dataset.id, file);
      await api('/v1/datasets/' + dataset.id + '/preview', { method: 'POST' });
      close();
      navigate('/datasets/' + dataset.id);
    } catch (failure) {
      if (dataset) {
        close();
        navigate('/datasets/' + dataset.id, { state: { uploadError: failure.message } });
      } else {
        setError(failure.message);
        setPending('');
      }
    }
  }

  return <Dialog title="Add dataset" description="Upload examples or try the synthetic sample dataset." close={close}>
    <form onSubmit={(event) => { event.preventDefault(); create(false); }}>
      <label className="field">Dataset name<input maxLength={80} placeholder="e.g. Customer activity" value={name} onChange={(event) => setName(event.target.value)} /></label>
      <Dropzone task={task} disabled={!!pending} onFiles={(newFiles) => setFiles(
        task.id === 'image-classification' ? [...new Map([...files, ...newFiles].map((file) => [file.name, file])).values()] : newFiles.slice(0, 1)
      )} />
      <FileList files={files} remove={(file) => setFiles(files.filter((item) => item !== file))} disabled={!!pending} />
      <label className="consent-check">
        <input type="checkbox" checked={dataConsent} disabled={!!pending} onChange={(event) => setDataConsent(event.target.checked)} />
        <span>
          <strong>Personal data consent:</strong> I confirm I have user consent to upload any personal information in these files (or that they contain no personal data).
        </span>
      </label>
      <div className="upload-tools"><a className="text-link" href={'/v1/tasks/' + task.id + '/template'}><Download size={15} /> Download template</a>
        <button type="button" className="button small" disabled={!!pending} onClick={() => create(true)}><FlaskConical size={15} />
          {pending === 'sample' ? 'Loading sample…' : 'Use sample dataset'}</button></div>
      <Notice>{error}</Notice>
      <footer className="dialog-actions"><button className="button" type="button" onClick={close}>Cancel</button>
        <button className="button primary" disabled={!files.length || !dataConsent || !!pending}>
          {pending === 'upload' ? 'Uploading…' : 'Preview dataset'} <ArrowRight size={16} /></button></footer>
    </form>
  </Dialog>;
}

function PreviewTable({ preview }) {
  return <div className="table-wrap panel"><table><thead><tr>{preview.columns.map((name) => <th key={name}>{name}</th>)}</tr></thead>
    <tbody>{preview.rows.map((row, i) => <tr key={i}>{preview.columns.map((name) => <td key={name}>
      <span className="preview-cell">{row[name] == null ? '—' : String(row[name])}</span></td>)}</tr>)}</tbody></table></div>;
}

function PiiGuardBanner({ datasetId, revision }) {
  const [report, setReport] = useState(null);
  useEffect(() => {
    let active = true;
    api('/v1/privacy/scan', { method: 'POST', data: { dataset_id: datasetId } })
      .then((res) => { if (active) setReport(res); })
      .catch(() => {});
    return () => { active = false; };
  }, [datasetId, revision]);
  if (!report) return null;
  return (
    <div className={'pii-banner ' + (report.has_potential_pii ? 'warning' : '')} role="status">
      {report.has_potential_pii ? <ShieldAlert size={18} /> : <ShieldCheck size={18} />}
      <div>
        <strong>
          {report.has_potential_pii
            ? `PII disclosure check flagged ${report.total_matches} potential match(es)`
            : `PII disclosure check passed (${report.rows_scanned} preview rows scanned)`}
        </strong>
        <span>{report.recommendation}</span>
        {!!report.columns?.length && (
          <div className="chip-list">
            {report.columns.map((col) => (
              <span className="data-chip" key={col.column}>
                {col.column}: <strong>{col.types.join(', ')} ({col.match_count})</strong>
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

function guessType(name, rows) {
  const entries = rows.map((row) => row[name]).filter((value) => value != null && String(value).trim() !== '');
  return entries.length > 0 && entries.every((value) => typeof value !== 'boolean' && Number.isFinite(Number(value))) ? 'numeric' : 'categorical';
}

function MappingPanel({ task, preview, submit, pending }) {
  const [mapping, setMapping] = useState(Object.fromEntries(task.fields.map((field) => [field, preview.columns.includes(field) ? field : ''])));
  const [types, setTypes] = useState(Object.fromEntries(preview.columns.map((column) => [column, guessType(column, preview.rows)])));
  const tabular = task.id.startsWith('tabular');
  const mapped = Object.values(mapping);
  const columns = preview.columns.filter((column) => !mapped.includes(column));
  const features = tabular ? Object.fromEntries(columns.filter((column) => types[column]).map((column) => [column, types[column]])) : {};
  const valid = mapped.every(Boolean) && new Set(mapped).size === mapped.length && (!tabular || Object.keys(features).length > 0);
  return <form className="panel section-panel" onSubmit={(event) => { event.preventDefault(); submit({ mapping, features }); }}>
    <div className="panel-heading"><h2>Map columns</h2><p>Match the required fields to columns in your uploaded data. Exclude any columns containing sensitive PII.</p></div>
    <div className="field-grid">
      {task.fields.map((field) => <label className="field" key={field}>{field}
        <select aria-label={field} value={mapping[field]} onChange={(event) => setMapping({ ...mapping, [field]: event.target.value })}>
          <option value="">Select column</option>{preview.columns.map((column) => <option key={column}>{column}</option>)}
        </select></label>)}
    </div>
    {task.id === 'question-answering' && <p className="muted">Use a zero-based Unicode character offset for answer_start.</p>}
    {tabular && <><h3 className="feature-title">Feature types</h3>
      <div className="field-grid">{columns.map((column) => <label key={column} className="field">{column}
        <select aria-label={column} value={types[column]} onChange={(event) => setTypes({ ...types, [column]: event.target.value })}>
          <option value="numeric">Numeric</option><option value="categorical">Categorical</option><option value="">Exclude</option>
        </select></label>)}</div></>}
    <div className="panel-actions"><button className="button primary" disabled={!valid || pending}><ClipboardCheck size={16} />
      {pending ? 'Submitting…' : 'Validate dataset'}</button></div>
  </form>;
}

function DatasetSummary({ summary }) {
  const splits = [['train', 'Training'], ['validation', 'Validation'], ['test', 'Test']];
  return <section className="panel section-panel">
    <div className="panel-heading"><h2>Dataset summary</h2><p>Seeded split · {summary.row_count} examples</p></div>
    <div className="split-bar" aria-label="Dataset split">{splits.map(([key]) => <span className={key} key={key}
      style={{ flexGrow: summary.splits[key] }} />)}</div>
    <div className="split-labels">{splits.map(([key, label]) => <div key={key}><i className={key} /><span>{label}</span><strong>{summary.splits[key]}</strong></div>)}</div>
    {summary.classes && <div className="summary-details"><h3>Class counts</h3><div className="chip-list">
      {Object.entries(summary.classes).map(([label, count]) => <span className="data-chip" key={label}>{label} <strong>{count}</strong></span>)}</div></div>}
    {summary.target && <div className="summary-details"><h3>Target values</h3><div className="chip-list">
      {Object.entries(summary.target).map(([label, value]) => <span className="data-chip" key={label}>{label} <strong>{Number(value.toPrecision(5))}</strong></span>)}</div></div>}
  </section>;
}

function newSubmissionKey() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, '0')).join('');
}

function TrainDialog({ data, task, close }) {
  const [preset, setPreset] = useState(task.default_preset || task.presets[0].id);
  const [useDevices, setUseDevices] = useState(false);
  const [error, setError] = useState('');
  const [pending, setPending] = useState(false);
  const [key, setKey] = useState(newSubmissionKey);
  const gpu = useResource(task.lane === 'gpu' ? '/v1/system' : null, 2500).data?.gpu;
  const navigate = useNavigate();
  const selected = task.presets.find((item) => item.id === preset);
  const distributed = task.id.startsWith('tabular-') && selected.trials > 1;
  async function start(event) {
    event.preventDefault();
    setPending(true);
    setError('');
    try {
      const result = await api('/v1/jobs', { method: 'POST', headers: { 'Idempotency-Key': key },
        data: { dataset_version_id: data.version.id, preset_id: preset, distributed, use_devices: distributed && useDevices } });
      navigate('/runs/' + result.job_id);
    } catch (failure) {
      setError(failure.message);
      setPending(false);
    }
  }
  return <Dialog title="Start training" description={'Train ' + task.model + ' on ' + data.name + '.'} close={close}>
    <form onSubmit={start}>
      <div className="preset-choices" role="radiogroup" aria-label="Training preset">{task.presets.map((item) => <label
        className={'choice ' + (preset === item.id ? 'chosen' : '')} key={item.id}>
        <input name="preset" type="radio" checked={preset === item.id} disabled={pending}
          onChange={() => { setPreset(item.id); setKey(newSubmissionKey()); }} />
        <span><strong>{item.name}</strong><small>{item.description}</small>
          <small>{item.row_limit.toLocaleString()} rows · {item.trials ? item.trials + (item.trials === 1 ? ' model fit' : ' model fits') : item.epochs + (item.epochs === 1 ? ' epoch' : ' epochs')}</small></span>
        <Lane value={task.lane} /></label>)}</div>
      {distributed && <label className="device-opt-in">
        <input type="checkbox" checked={useDevices} disabled={pending}
          onChange={(event) => { setUseDevices(event.target.checked); setKey(newSubmissionKey()); }} />
        <span><strong>Allow paired devices for this run</strong>
          <small>Paired remote SSH servers receive training rows and validation features (never test rows). Paired phones receive only integer validation predictions and reference labels.</small></span>
      </label>}
      {gpu && gpu.state !== 'ready' && <Notice type="info">{gpu.reason}. This run will queue for the GPU.</Notice>}
      <Notice>{error || (data.version.summary.row_count > selected.row_limit ? 'The dataset exceeds this preset’s row limit.' : '')}</Notice>
      <footer className="dialog-actions"><button className="button" type="button" onClick={close}>Cancel</button>
        <button className="button primary" disabled={pending || data.version.summary.row_count > selected.row_limit}>
          <Play size={15} /> {pending ? 'Queueing…' : 'Queue training'}</button></footer>
    </form>
  </Dialog>;
}

export function Dataset({ catalog }) {
  const { datasetId } = useParams();
  const location = useLocation();
  const path = '/v1/datasets/' + datasetId;
  const result = useResource(path, 1250);
  const [error, setError] = useState(location.state?.uploadError || '');
  const [pending, setPending] = useState(false);
  const [training, setTraining] = useState(false);
  const data = result.data;
  const project = useResource(data ? '/v1/projects/' + data.project_id : null).data;
  if (!data) return result.error ? <Notice>{result.error}</Notice> : <Loading />;
  const task = catalog[data.task];
  async function doAction(action) {
    setError('');
    setPending(true);
    try {
      await action();
    } catch (failure) {
      setError(failure.message);
    } finally {
      result.refresh();
      setPending(false);
    }
  }
  const previewing = ['queued', 'running'].includes(data.preview_status);
  return <>
    <Crumbs items={ [['Projects', '/projects'], [project?.name || 'Project', '/projects/' + data.project_id], ['Dataset']] } />
    <PageTitle title={data.name} description={task.name + ' dataset'} icon={<span className="task-icon"><Database size={22} /></span>}
      actions={<><Status value={data.status} />{data.status === 'ready' && <button className="button primary" disabled={!task.available}
        onClick={() => setTraining(true)}><Play size={16} /> Start training</button>}</>} />
    <Notice>{error || result.error || data.error}</Notice>
    {data.status === 'draft' && <>
      <section className="panel section-panel"><div className="panel-heading"><h2>Source files</h2></div>
        <Dropzone task={task} disabled={pending || previewing} onFiles={(files) => doAction(async () => {
          for (const file of files) await uploadFile(datasetId, file);
          await api(path + '/preview', { method: 'POST' });
        })} />
        <FileList files={data.files} disabled={pending || previewing}
          remove={(file) => doAction(() => api(path + '/files/' + file.id, { method: 'DELETE' }))} />
        {!data.preview && !previewing && data.files.length > 0 && <button className="button" disabled={pending}
          onClick={() => doAction(() => api(path + '/preview', { method: 'POST' }))}>Preview dataset <ArrowRight size={16} /></button>}
      </section>
      {previewing && <Loading />}
      {data.preview && <>
        <PiiGuardBanner datasetId={datasetId} revision={data.revision} />
        <section className="stack-section"><header className="section-header"><div><h2>Data preview</h2><p>{data.preview.row_count} rows · first {data.preview.rows.length} shown</p></div></header>
          <PreviewTable preview={data.preview} /></section>
        <MappingPanel key={data.id + ':' + data.revision} task={task} preview={data.preview} pending={pending}
          submit={(mapping) => doAction(() => api(path + '/complete', { method: 'POST', data: mapping }))} />
      </>}
    </>}
    {data.status === 'validating' && <Notice type="info">The CPU worker is checking the upload and building its splits.</Notice>}
    {data.validation_job_id && <Link className="text-link validation-link" to={'/runs/' + data.validation_job_id}>View validation activity <ArrowRight size={15} /></Link>}
    {data.version && <DatasetSummary summary={data.version.summary} />}
    {data.status === 'ready' && !task.available && <Notice type="info">The operator must enable a qualified preset for this task.</Notice>}
    {data.status === 'invalid' && <Link className="button" to={'/projects/' + data.project_id}>Return to project</Link>}
    {training && <TrainDialog data={data} task={task} close={() => setTraining(false)} />}
  </>;
}
