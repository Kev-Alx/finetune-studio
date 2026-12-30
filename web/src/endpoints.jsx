import { useState } from 'react';
import { useParams } from 'react-router-dom';
import { ArrowUpRight, Code2, KeyRound, Play, Plus, RotateCcw, Workflow } from 'lucide-react';
import { api, useResource } from './api';
import { EndpointTable } from './projects';
import { CopyButton, Crumbs, DateText, Dialog, Empty, Lane, Loading, Notice, PageTitle, Status } from './ui';

function exampleFor(endpoint, task) {
  if (!task.id.startsWith('tabular')) return task.example;
  return { features: Object.fromEntries(Object.entries(endpoint.schema.features).map(([name, type]) =>
    [name, task.example.features?.[name] ?? (type === 'numeric' ? 0 : 'example')])) };
}

const label = (name) => (name[0].toUpperCase() + name.slice(1)).replaceAll('_', ' ');

function Playground({ endpoint, task, url }) {
  const example = exampleFor(endpoint, task);
  const [inputs, setInputs] = useState(example.features || example);
  const [image, setImage] = useState(null);
  const [result, setResult] = useState(null);
  const [latency, setLatency] = useState(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  const imageTask = task.id === 'image-classification';
  const fields = endpoint.schema.features;
  const tabular = task.id.startsWith('tabular');
  const put = (key, value) => setInputs({ ...inputs, [key]: value });
  async function predict(event) {
    event.preventDefault();
    setPending(true);
    setError('');
    setResult(null);
    const started = performance.now();
    try {
      let data = inputs;
      if (imageTask) {
        data = new FormData();
        data.append('image', image);
      } else if (tabular) {
        data = { features: Object.fromEntries(Object.entries(inputs).filter(([, value]) => value !== '')
          .map(([name, value]) => [name, fields[name] === 'numeric' ? Number(value) : value])) };
      }
      setResult(await api('/v1/endpoints/' + endpoint.id + '/playground', { method: 'POST', data }));
      setLatency(Math.round(performance.now() - started));
    } catch (failure) {
      setError(failure.message);
    } finally {
      setPending(false);
    }
  }
  const quote = (value) => "'" + value.replaceAll("'", "'\\''") + "'";
  const flags = imageTask ? "  -F 'image=@example.png'" : "  -H 'Content-Type: application/json' \\\n  -d " + quote(JSON.stringify(example));
  const curl = "curl -X POST " + quote(url) + " \\\n  -H \"Authorization: Bearer $FINETUNE_API_KEY\" \\\n" + flags;
  return <>
    <section className="playground panel">
      <form className="playground-form" onSubmit={predict}>
        <div className="panel-heading"><h2>Input</h2><p>Run a prediction on the active version.</p></div>
        {imageTask ? <label className="field">Image<input type="file" accept="image/png,image/jpeg" required
          onChange={(event) => setImage(event.target.files[0] || null)} /></label>
          : Object.entries(inputs).map(([name, value]) => <label className="field" key={name}>{label(name)}
            {tabular ? <input value={value} type={fields[name] === 'numeric' ? 'number' : 'text'} step="any" maxLength={120}
              onChange={(event) => put(name, event.target.value)} /> : <textarea value={value} required rows={name === 'context' || name === 'document' ? 6 : 3}
              onChange={(event) => put(name, event.target.value)} />}</label>)}
        <Notice>{error}</Notice><div className="panel-actions">
          {!imageTask && <button className="button" type="button" onClick={() => setInputs(example.features || example)}>Reset example</button>}
          <button className="button primary" disabled={pending || (imageTask && !image)}><Play size={15} />
            {pending ? 'Running…' : 'Run prediction'}</button></div>
      </form>
      <div className="playground-response">
        <div className="response-header"><h2>Response</h2>{latency != null && result && <span className="lane">{latency} ms</span>}</div>
        {result ? <><pre aria-label="Prediction result">{JSON.stringify(result, null, 2)}</pre><CopyButton value={JSON.stringify(result, null, 2)} /></>
          : <div className="response-empty"><Code2 size={25} /><p>{pending ? 'Waiting for a prediction…' : 'The prediction response will appear here.'}</p></div>}
      </div>
    </section>
    <section className="stack-section panel section-panel">
      <div className="section-header compact"><div><h2>Call from your code</h2><p>Create an API key and set FINETUNE_API_KEY in your environment.</p></div>
        <CopyButton value={curl} label="Copy request" /></div>
      <pre className="request-code">{curl}</pre>
    </section>
  </>;
}

function Versions({ endpoint, refresh }) {
  const [selected, setSelected] = useState('');
  const [error, setError] = useState('');
  const [pending, setPending] = useState(false);
  async function switchModel() {
    setPending(true);
    setError('');
    try {
      await api('/v1/endpoints/' + endpoint.id + '/version', { method: 'PUT',
        data: { model_version_id: selected, expected_revision: endpoint.revision } });
      setSelected('');
    } catch (failure) {
      setError(failure.message);
    } finally {
      setPending(false);
      refresh();
    }
  }
  return <>
    <div className="stack-section section-header"><div><h2>Compatible model versions</h2>
      <p>Deploy or roll back while keeping the same endpoint URL and keys.</p></div></div>
    <div className="table-wrap panel"><table><thead><tr><th>Version</th><th>Created</th><th>State</th><th><span className="sr-only">Deploy version</span></th></tr></thead><tbody>
      {endpoint.versions.map((version) => <tr key={version.id}><td className="mono" title={version.id}>{version.id.slice(0, 16)}…</td>
        <td><DateText value={version.created_at} /></td><td>{version.id === endpoint.version_id ? <Status value="active" /> : 'Available'}</td>
        <td>{version.id !== endpoint.version_id && <button className="button small" onClick={() => { setSelected(version.id); setError(''); }}>
          <RotateCcw size={14} /> Use version</button>}</td></tr>)}
    </tbody></table></div>
    {selected && <Dialog title="Switch model version" description="New requests will use the selected version after the revision changes."
      close={() => setSelected('')}><code className="mono wrap">{selected}</code><Notice>{error}</Notice>
      <footer className="dialog-actions"><button className="button" onClick={() => setSelected('')}>Cancel</button>
        <button className="button primary" disabled={pending} onClick={switchModel}>{pending ? 'Switching…' : 'Switch version'}</button></footer></Dialog>}
  </>;
}

function Keys({ endpoint, refresh }) {
  const [creating, setCreating] = useState(false);
  const [key, setKey] = useState(null);
  const [name, setName] = useState('');
  const [days, setDays] = useState(30);
  const [error, setError] = useState('');
  const [pending, setPending] = useState(false);
  const [revoking, setRevoking] = useState(null);
  async function create(event) {
    event.preventDefault();
    setPending(true);
    setError('');
    try {
      setKey(await api('/v1/endpoints/' + endpoint.id + '/keys', { method: 'POST', data: { name, expires_in_days: days } }));
      refresh();
    } catch (failure) {
      setError(failure.message);
    } finally {
      setPending(false);
    }
  }
  async function revoke() {
    setPending(true);
    setError('');
    try {
      await api('/v1/keys/' + revoking.id, { method: 'DELETE' });
      setRevoking(null);
      refresh();
    } catch (failure) {
      setError(failure.message);
    } finally {
      setPending(false);
    }
  }
  function close() {
    setCreating(false);
    setKey(null);
    setName('');
    setError('');
  }
  return <>
    <header className="section-header stack-section"><div><h2>API keys</h2><p>Authenticate clients with an expiring key scoped to this endpoint.</p></div>
      <button className="button primary" onClick={() => { setError(''); setCreating(true); }}><Plus size={16} /> New API key</button></header>
    {!endpoint.keys.length ? <Empty icon={KeyRound} title="No API keys yet">Generate a key to call this endpoint from another program.</Empty>
      : <div className="table-wrap panel"><table><thead><tr><th>Name</th><th>Status</th><th>Expires</th><th><span className="sr-only">Key actions</span></th></tr></thead><tbody>
        {endpoint.keys.map((item) => <tr key={item.id}><td><strong>{item.name}</strong></td><td><Status value={item.status} /></td>
          <td><DateText value={item.expires_at} /></td><td>{item.status === 'active' && <button className="button small" onClick={() => setRevoking(item)}>Revoke</button>}</td></tr>)}
      </tbody></table></div>}
    {creating && <Dialog title={key ? 'Copy your API key' : 'Create API key'} description={key ? 'This is the only time the secret is shown.' : 'The new key grants prediction access to this endpoint.'}
      close={close}>
      {key ? <><div className="secret-wrap"><code>{key.secret}</code><CopyButton value={key.secret} /></div>
        <footer className="dialog-actions"><button className="button primary" onClick={close}>Done</button></footer></>
        : <form onSubmit={create}><label className="field">Key name<input required maxLength={80} autoFocus placeholder="e.g. Demo client"
          value={name} onChange={(event) => setName(event.target.value)} /></label>
          <label className="field">Expiration<select value={days} onChange={(event) => setDays(Number(event.target.value))}>
            {[1, 7, 30, 90].map((day) => <option key={day} value={day}>{day} {day === 1 ? 'day' : 'days'}</option>)}</select></label>
          <Notice>{error}</Notice><footer className="dialog-actions"><button className="button" type="button" onClick={close}>Cancel</button>
            <button className="button primary" disabled={pending || !name.trim()}>{pending ? 'Creating…' : 'Create key'}</button></footer></form>}
    </Dialog>}
    {revoking && <Dialog title="Revoke API key" description={'Clients using ' + revoking.name + ' will lose access immediately.'}
      close={() => setRevoking(null)}><Notice>{error}</Notice><footer className="dialog-actions">
      <button className="button" onClick={() => setRevoking(null)}>Cancel</button>
      <button className="button danger" disabled={pending} onClick={revoke}>{pending ? 'Revoking…' : 'Revoke key'}</button></footer></Dialog>}
  </>;
}

function Compute({ endpoint, task, refresh }) {
  const [selection, setSelection] = useState(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  const gpu = useResource(task.inference_devices.includes('gpu') ? '/v1/system' : null, 2500).data?.gpu;
  const device = selection ?? endpoint.inference_device;
  async function save(event) {
    event.preventDefault();
    setPending(true);
    setError('');
    try {
      await api('/v1/endpoints/' + endpoint.id + '/compute', { method: 'PUT',
        data: { inference_device: device, expected_revision: endpoint.revision } });
      setSelection(null);
    } catch (failure) {
      setError(failure.message);
    } finally {
      refresh();
      setPending(false);
    }
  }
  return <form className="panel section-panel" onSubmit={save}>
    <div className="panel-heading"><h2>Inference compute</h2>
      <p>{task.inference_devices.length > 1 ? 'GPU inference shares the device with training. CPU inference runs independently.'
        : 'This tabular model serves predictions on CPU.'}</p></div>
    <label className="field">Inference device<select aria-label="Inference device" disabled={pending}
      value={device} onChange={(event) => setSelection(event.target.value)}>
      {task.inference_devices.map((item) => <option key={item} value={item}>{item.toUpperCase()}</option>)}
    </select></label>
    {device === 'gpu' && gpu && gpu.state !== 'ready' && <Notice type="info">{gpu.reason}.</Notice>}
    <Notice>{error}</Notice>
    <div className="panel-actions"><button className="button primary" disabled={pending || device === endpoint.inference_device}>
      {pending ? 'Saving…' : 'Save compute'}</button></div>
  </form>;
}

export function Endpoints() {
  const result = useResource('/v1/endpoints', 5000);
  return <><PageTitle title="Endpoints" description="Manage private REST endpoints and the model versions they serve."
    actions={<a className="button" href="/openapi.json" target="_blank" rel="noreferrer">OpenAPI schema <ArrowUpRight size={15} /></a>} />
    <Notice>{result.error}</Notice>
    {result.data ? <EndpointTable endpoints={result.data} includeProject /> : !result.error && <Loading />}</>;
}

export function Endpoint({ catalog }) {
  const { endpointId } = useParams();
  const result = useResource('/v1/endpoints/' + endpointId, 5000);
  const [tab, setTab] = useState('Playground');
  const endpoint = result.data;
  if (!endpoint) return result.error ? <Notice>{result.error}</Notice> : <Loading />;
  const url = window.location.origin + '/v1/endpoints/' + endpoint.id + '/predict';
  return <>
    <Crumbs items={ [['Endpoints', '/endpoints'], [endpoint.name]] } />
    <PageTitle title={endpoint.name} description={catalog[endpoint.task].name + ' · private endpoint'}
      icon={<span className="task-icon"><Workflow size={22} /></span>}
      actions={<><Status value="active" /><CopyButton value={url} label="Copy endpoint URL" /></>} />
    <div className="endpoint-summary panel"><span className="lane">POST</span><code>{new URL(url).pathname}</code>
      <Lane value={endpoint.inference_device} />
      <span className="muted">Revision {endpoint.revision}</span></div>
    <Notice>{result.error}</Notice>
    <div className="tabs" aria-label="Endpoint views">{['Playground', 'Compute', 'Versions', 'API keys'].map((name) =>
      <button key={name} className={tab === name ? 'active' : ''} aria-current={tab === name ? 'page' : undefined}
        onClick={() => setTab(name)}>{name}</button>)}</div>
    {tab === 'Playground' && <Playground key={endpoint.id} endpoint={endpoint} task={catalog[endpoint.task]} url={url} />}
    {tab === 'Compute' && <Compute endpoint={endpoint} task={catalog[endpoint.task]} refresh={result.refresh} />}
    {tab === 'Versions' && <Versions endpoint={endpoint} refresh={result.refresh} />}
    {tab === 'API keys' && <Keys endpoint={endpoint} refresh={result.refresh} />}
  </>;
}
