import { useEffect, useState } from 'react';
import { Laptop, Plus, Server, Smartphone, Terminal } from 'lucide-react';
import QRCode from 'qrcode';
import { api, useResource } from './api';
import { CopyButton, Dialog, Empty, Loading, Notice, PageTitle, Status } from './ui';

const workerPath = '/v1/device-worker';
const sessionKey = 'finetune-compute-device';
const joinPath = '/join-compute';
const loopback = ['localhost', '127.0.0.1', '[::1]'].includes(window.location.hostname);

function PairDialog({ projects, close, refresh }) {
  const [name, setName] = useState('');
  const [kind, setKind] = useState('browser');
  const [project, setProject] = useState(projects[0].id);
  const [sshHost, setSshHost] = useState('');
  const [sshPort, setSshPort] = useState('22');
  const [sshUser, setSshUser] = useState('kevin');
  const [remoteDir, setRemoteDir] = useState('~/finetune-studio');
  const [error, setError] = useState('');
  const [pending, setPending] = useState(false);
  const [pair, setPair] = useState(null);
  const [qr, setQr] = useState('');

  const link = pair ? window.location.origin + joinPath + '#code=' + pair.code : '';

  useEffect(() => {
    if (!link || kind !== 'browser') return undefined;
    let active = true;
    QRCode.toDataURL(link, { width: 260, margin: 4 }).then((image) => {
      if (active) setQr(image);
    }).catch(() => {
      if (active) setError('Use the pairing link if the QR code is unavailable.');
    });
    return () => { active = false; };
  }, [link, kind]);

  async function create(event) {
    event.preventDefault();
    setPending(true);
    setError('');
    try {
      if (kind === 'ssh') {
        const portNum = Number(sshPort);
        if (!Number.isInteger(portNum) || portNum < 1 || portNum > 65535) {
          throw new Error('Enter a valid SSH port between 1 and 65535.');
        }
        const enrolled = await api('/v1/devices/ssh', {
          method: 'POST',
          data: {
            name: name.trim(),
            project_id: project,
            ssh_host: sshHost.trim(),
            ssh_port: portNum,
            ssh_user: sshUser.trim(),
            remote_dir: remoteDir.trim() || '~/finetune-studio',
          },
        });
        setPair(enrolled);
      } else {
        setPair(await api('/v1/devices', { method: 'POST', data: { name: name.trim(), kind, project_id: project } }));
      }
      refresh();
    } catch (failure) {
      setError(failure.message);
    } finally {
      setPending(false);
    }
  }

  return (
    <Dialog
      title={pair ? (kind === 'ssh' ? 'Connect remote server over SSH' : 'Connect your device') : 'Add device'}
      description={
        pair
          ? 'The pairing code is single-use, stored only as an HMAC-SHA256 digest, and expires after 10 minutes.'
          : 'Enroll a phone, remote SSH server, or Linux workstation for opted-in tabular training runs.'
      }
      close={close}
      wide={kind === 'ssh'}
    >
      <Notice>{error}</Notice>
      {pair ? (
        <div className="device-pair">
          {kind === 'browser' ? (
            <>
              {qr && <img className="pair-qr" src={qr} alt="Scan to pair this phone or browser" width="260" height="260" />}
              <p>Scan with your phone camera, then tap <strong>Pair and start</strong>.</p>
              {loopback && <Notice type="info">Open Studio at a reachable HTTPS address before pairing another physical device.</Notice>}
              <label className="field">Pairing link<input readOnly value={link} onFocus={(event) => event.target.select()} /></label>
              <CopyButton value={link} label="Copy pairing link" />
            </>
          ) : kind === 'ssh' ? (
            <>
              <div className="privacy-box" style={{ marginTop: 0 }}>
                <div className="privacy-box-head">
                  <span><Terminal size={14} style={{ verticalAlign: 'text-bottom' }} /> SSH Target</span>
                  <span className="mono">{pair.ssh_target}</span>
                </div>
                <p style={{ margin: 0 }}>
                  Connect over SSH to launch the isolated candidate-fit worker. The server receives only training rows and validation features (never held-out test splits or validation targets) and authenticates with a revocable 1-day token.
                </p>
              </div>
              <label className="field">SSH launch command
                <pre className="request-code" style={{ whiteSpace: 'pre-wrap', wordBreak: 'break-all' }}>{pair.ssh_command}</pre>
              </label>
              <CopyButton value={pair.ssh_command} label="Copy SSH command" />
              <label className="field" style={{ marginTop: 12 }}>One-time pairing code (paste when prompted)
                <input readOnly value={pair.code} onFocus={(event) => event.target.select()} />
              </label>
              <CopyButton value={pair.code} label="Copy pairing code" />
            </>
          ) : (
            <>
              <p>From the project checkout on the workstation, run this command and enter the pairing code when prompted.</p>
              <pre className="request-code">{'python -m tune.device_worker --url ' + window.location.origin +
                (loopback ? ' --allow-local-http' : '')}</pre>
              <label className="field">Pairing code<input readOnly value={pair.code} onFocus={(event) => event.target.select()} /></label>
              <CopyButton value={pair.code} label="Copy pairing code" />
            </>
          )}
          <footer className="dialog-actions"><button className="button primary" onClick={close}>Done</button></footer>
        </div>
      ) : (
        <form onSubmit={create}>
          <label className="field">
            Device name
            <input
              autoFocus
              value={name}
              onChange={(event) => setName(event.target.value)}
              maxLength={80}
              required
              placeholder={kind === 'ssh' ? 'e.g. NDHU SSH Server' : 'e.g. Demo phone'}
            />
          </label>
          <label className="field">
            Project
            <select value={project} onChange={(event) => setProject(event.target.value)}>
              {projects.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
            </select>
          </label>
          <label className="field">
            Device type
            <select value={kind} onChange={(event) => setKind(event.target.value)}>
              <option value="browser">Phone or browser (QR · validation scores)</option>
              <option value="ssh">Remote server (SSH · candidate fits)</option>
              <option value="laptop">Linux laptop or workstation (candidate fits)</option>
            </select>
          </label>
          {kind === 'ssh' && (
            <>
              <div className="field-grid">
                <label className="field">
                  SSH host / IP
                  <input
                    value={sshHost}
                    onChange={(event) => setSshHost(event.target.value)}
                    placeholder="134.208.3.83"
                    required
                    maxLength={253}
                  />
                </label>
                <label className="field">
                  SSH port
                  <input
                    type="number"
                    min={1}
                    max={65535}
                    value={sshPort}
                    onChange={(event) => setSshPort(event.target.value)}
                    placeholder="22481"
                    required
                  />
                </label>
              </div>
              <div className="field-grid">
                <label className="field">
                  SSH username
                  <input
                    value={sshUser}
                    onChange={(event) => setSshUser(event.target.value)}
                    placeholder="kevin"
                    required
                    maxLength={32}
                  />
                </label>
                <label className="field">
                  Remote directory
                  <input
                    value={remoteDir}
                    onChange={(event) => setRemoteDir(event.target.value)}
                    placeholder="~/finetune-studio"
                    required
                    maxLength={120}
                  />
                </label>
              </div>
            </>
          )}
          <footer className="dialog-actions">
            <button className="button" type="button" onClick={close}>Cancel</button>
            <button
              className="button primary"
              disabled={pending || !name.trim() || (kind === 'ssh' && (!sshHost.trim() || !sshUser.trim() || !sshPort))}
            >
              Create pairing code
            </button>
          </footer>
        </form>
      )}
    </Dialog>
  );
}

export function Devices() {
  const devices = useResource('/v1/devices', 1500);
  const projects = useResource('/v1/projects');
  const [pairing, setPairing] = useState(false);
  const [revoke, setRevoke] = useState(null);
  const [error, setError] = useState('');
  const [pending, setPending] = useState(false);
  const tabular = projects.data?.filter((project) => project.task.startsWith('tabular-')) || [];

  async function remove() {
    setPending(true);
    setError('');
    try {
      await api('/v1/devices/' + revoke.id, { method: 'DELETE' });
      setRevoke(null);
      devices.refresh();
    } catch (failure) {
      setError(failure.message);
    } finally {
      setPending(false);
    }
  }

  return (
    <>
      <PageTitle
        title="My Devices"
        description="Pair phones, remote SSH servers, or Linux workstations to accelerate opted-in tabular runs."
        actions={
          <button className="button primary" disabled={!tabular.length} onClick={() => setPairing(true)}>
            <Plus size={16} /> Add device
          </button>
        }
      />
      <Notice>{devices.error || projects.error || (!revoke && error)}</Notice>
      {!devices.data || !projects.data ? (
        <Loading />
      ) : !devices.data.length ? (
        <Empty icon={Server} title="No devices paired">
          {tabular.length
            ? 'Add a phone (QR) or a remote SSH compute server to a tabular project.'
            : 'Create a tabular project to pair a device or remote SSH server.'}
        </Empty>
      ) : (
        <div className="table-wrap panel">
          <table>
            <thead>
              <tr>
                <th>Device</th>
                <th>Project</th>
                <th>Connection &amp; Work</th>
                <th>Status</th>
                <th><span className="sr-only">Actions</span></th>
              </tr>
            </thead>
            <tbody>
              {devices.data.map((device) => (
                <tr key={device.id}>
                  <td>
                    <strong style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                      {device.transport === 'ssh' ? (
                        <Server size={14} />
                      ) : device.kind === 'browser' ? (
                        <Smartphone size={14} />
                      ) : (
                        <Laptop size={14} />
                      )}
                      {device.name}
                    </strong>
                    {device.transport === 'ssh' && (
                      <div className="micro mono muted" style={{ marginTop: 2 }}>
                        ssh://{device.ssh_user}@{device.ssh_host}:{device.ssh_port}
                      </div>
                    )}
                  </td>
                  <td>{device.project_name}</td>
                  <td>
                    {device.transport === 'ssh'
                      ? 'Remote SSH · Candidate fits'
                      : device.kind === 'browser'
                      ? 'Browser QR · Validation scores'
                      : 'Linux worker · Candidate fits'}
                  </td>
                  <td><Status value={device.status} /></td>
                  <td>
                    {!['expired', 'revoked'].includes(device.status) && (
                      <button className="button small" onClick={() => { setError(''); setRevoke(device); }}>
                        Revoke
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {pairing && <PairDialog projects={tabular} close={() => setPairing(false)} refresh={devices.refresh} />}
      {revoke && (
        <Dialog
          title={'Revoke ' + revoke.name}
          description="The device will lose access immediately. Unfinished work will return to the server queue."
          close={() => { if (!pending) setRevoke(null); }}
        >
          <Notice>{error}</Notice>
          <footer className="dialog-actions">
            <button className="button" disabled={pending} onClick={() => setRevoke(null)}>Cancel</button>
            <button className="button danger" disabled={pending} onClick={remove}>Revoke device</button>
          </footer>
        </Dialog>
      )}
    </>
  );
}

function savedDevice() {
  try { return JSON.parse(sessionStorage.getItem(sessionKey)); } catch { return null; }
}

function saveDevice(value) {
  try {
    if (value) sessionStorage.setItem(sessionKey, JSON.stringify(value));
    else sessionStorage.removeItem(sessionKey);
  } catch {
    // A paired device can keep working in memory when browser storage is unavailable.
  }
}

function runScore(worker, data, signal) {
  return new Promise((resolve, reject) => {
    if (signal.aborted) { reject(signal.reason); return; }
    const abort = () => reject(signal.reason);
    signal.addEventListener('abort', abort, { once: true });
    const finish = (callback, value) => {
      signal.removeEventListener('abort', abort);
      callback(value);
    };
    worker.onmessage = (event) => finish(resolve, event.data);
    worker.onerror = () => finish(reject, new Error('This browser could not score the candidate.'));
    worker.postMessage(data);
  });
}

export function JoinDevice() {
  const [code, setCode] = useState(() => new URLSearchParams(window.location.hash.slice(1)).get('code') || '');
  const [device, setDevice] = useState(() => code ? null : savedDevice());
  const [enabled, setEnabled] = useState(false);
  const [status, setStatus] = useState('Paused');
  const [completed, setCompleted] = useState(0);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!enabled || !device) return undefined;
    const controller = new AbortController();
    const { signal } = controller;
    const headers = { Authorization: 'Bearer ' + device.token };
    let timer;
    let scorer;
    try {
      scorer = new Worker(new URL('./score-worker.js', import.meta.url), { type: 'module' });
    } catch {
      setError('This browser does not support the scoring worker.');
      setEnabled(false);
      return undefined;
    }
    let polling = false;
    const background = () => {
      if (!document.hidden) poll();
    };
    async function poll() {
      if (signal.aborted || polling) return;
      window.clearTimeout(timer);
      if (document.hidden) {
        setStatus('Paused while this tab is hidden');
        return;
      }
      polling = true;
      let attempt;
      let finished = false;
      try {
        const claimed = await api(workerPath + '/claim', { method: 'POST', headers, signal });
        if (!claimed) {
          setStatus('Connected · waiting for validation work');
          setError('');
          return;
        }
        attempt = workerPath + '/jobs/' + claimed.job_id + '/' + claimed.generation;
        setStatus('Scoring a candidate');
        const inputs = await api(attempt + '/work', { headers, signal });
        if (document.hidden) return;
        const result = await runScore(scorer, { task: claimed.task, ...inputs }, signal);
        if (document.hidden || signal.aborted) return;
        await api(attempt + '/complete', { method: 'POST', headers, signal, data: { result } });
        finished = true;
        setCompleted((count) => count + 1);
        setStatus('Score accepted · waiting for more work');
        setError('');
      } catch (failure) {
        if (signal.aborted) return;
        if (failure.status === 401) {
          saveDevice(null);
          setDevice(null);
          setEnabled(false);
          setError('Device access expired or was revoked. Use a fresh pairing link.');
        } else if (failure.status !== 409) {
          setError('Connection or scoring interrupted. Retrying when this tab is active.');
        }
      } finally {
        if (attempt && !finished) api(attempt + '/release', { method: 'POST', headers, keepalive: true }).catch(() => {});
        polling = false;
        if (!signal.aborted) timer = window.setTimeout(poll, finished ? 2600 : 1350);
      }
    }
    document.addEventListener('visibilitychange', background);
    poll();
    return () => {
      controller.abort();
      scorer.terminate();
      window.clearTimeout(timer);
      document.removeEventListener('visibilitychange', background);
    };
  }, [enabled, device]);

  async function pair(event) {
    event.preventDefault();
    setPending(true);
    setError('');
    try {
      if (!window.isSecureContext) throw new Error('Open the pairing link over HTTPS.');
      const paired = await api(workerPath + '/pair', { method: 'POST', data: { code: code.trim(), kind: 'browser' } });
      saveDevice(paired);
      window.history.replaceState(window.history.state, '', joinPath);
      setCode('');
      setDevice(paired);
      setCompleted(0);
      setStatus('Connecting');
      setEnabled(true);
    } catch (failure) {
      setError(failure.message);
    } finally {
      setPending(false);
    }
  }
  return <main className="sign-in"><div className="panel sign-in-card device-join">
    <Smartphone size={28} className="device-icon" aria-hidden="true" />
    <h1>{device ? device.name : 'Pair with Finetune Studio'}</h1>
    {device ? <>
      <p>{device.project_name} · Validation worker</p>
      <div aria-live="polite"><strong>{enabled ? status : 'Paused'}</strong>
        <p>{completed} {completed === 1 ? 'score submitted' : 'scores submitted'} in this session</p></div>
      <Notice>{error}</Notice>
      <p className="muted">Keep this tab open and visible while you contribute.</p>
      <button className="button primary" onClick={() => { setStatus('Connecting'); setEnabled(!enabled); }}>
        {enabled ? 'Pause compute' : 'Resume compute'}</button>
      <button className="button" onClick={() => { saveDevice(null); setEnabled(false); setDevice(null); }}>Forget device</button>
    </> : <form onSubmit={pair}>
      <p>This browser will score predictions on the selected project’s validation data while the tab is visible.</p>
      <label className="field">Pairing code<input value={code} required onChange={(event) => setCode(event.target.value)}
        autoComplete="off" autoCapitalize="none" spellCheck={false} /></label>
      <Notice>{error}</Notice>
      <button className="button primary" disabled={pending || !code.trim()}>Pair and start</button>
    </form>}
  </div></main>;
}
