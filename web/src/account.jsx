import { useEffect, useState } from 'react';
import { KeyRound, Lock, ShieldAlert, Trash2, UserPlus } from 'lucide-react';
import { api, setSession } from './api';
import { DateText, Dialog, Notice, Status } from './ui';

export function AuthGate({ onAuthenticated, initialError = '' }) {
  const [mode, setMode] = useState('login');
  const [methods, setMethods] = useState(null);
  const [notice, setNotice] = useState(null);
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [displayName, setDisplayName] = useState('');
  const [email, setEmail] = useState('');
  const [consent, setConsent] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState(initialError);

  useEffect(() => {
    let active = true;
    Promise.all([api('/auth/methods'), api('/auth/privacy-notice')])
      .then(([m, n]) => {
        if (!active) return;
        setMethods(m);
        setNotice(n);
      })
      .catch((err) => {
        if (active) setError(err.message);
      });
    return () => { active = false; };
  }, []);

  async function submitLogin(event) {
    event.preventDefault();
    setPending(true);
    setError('');
    try {
      const session = await api('/auth/login-password', {
        method: 'POST',
        data: { username: username.trim(), password },
      });
      setSession(session);
      onAuthenticated(session);
    } catch (failure) {
      setError(failure.message);
    } finally {
      setPending(false);
    }
  }

  async function submitRegister(event) {
    event.preventDefault();
    if (!consent) {
      setError('Please consent to personal data collection before creating your account.');
      return;
    }
    setPending(true);
    setError('');
    try {
      const payload = {
        username: username.trim(),
        password,
        consent_accepted: true,
        consent_version: notice?.version || '2026-12-v1',
      };
      if (displayName.trim()) payload.display_name = displayName.trim();
      if (email.trim()) payload.email = email.trim();
      const session = await api('/auth/register', { method: 'POST', data: payload });
      setSession(session);
      onAuthenticated(session);
    } catch (failure) {
      setError(failure.message);
    } finally {
      setPending(false);
    }
  }

  return (
    <div className="panel auth-card">
      <h1>{mode === 'login' ? 'Sign in to Finetune Studio' : 'Create your Studio account'}</h1>
      <p>
        {mode === 'login'
          ? 'Identity verification protects your projects, datasets, training runs, and private endpoints.'
          : 'Create a private workspace account for your projects, datasets, training runs, and endpoints.'}
      </p>

      <div className="auth-tabs" role="tablist" aria-label="Authentication mode">
        <button
          type="button"
          role="tab"
          aria-selected={mode === 'login'}
          className={mode === 'login' ? 'active' : ''}
          onClick={() => { setMode('login'); setError(''); }}
        >
          Sign in
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mode === 'register'}
          className={mode === 'register' ? 'active' : ''}
          onClick={() => { setMode('register'); setError(''); }}
        >
          Create account
        </button>
      </div>

      <Notice>{error}</Notice>

      {mode === 'login' ? (
        <form onSubmit={submitLogin}>
          <label className="field">
            Username
            <input
              autoFocus
              autoComplete="username"
              value={username}
              onChange={(event) => setUsername(event.target.value)}
              placeholder="e.g. kevin_ndhu"
              required
              minLength={3}
              maxLength={32}
            />
          </label>
          <label className="field">
            Password
            <input
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              placeholder="Enter your password"
              required
              maxLength={128}
            />
          </label>
          <button className="button primary auth-full" disabled={pending || !username.trim() || !password}>
            <Lock size={15} /> {pending ? 'Signing in…' : 'Sign in with password'}
          </button>
        </form>
      ) : (
        <form onSubmit={submitRegister}>
          <label className="field">
            Username
            <input
              autoFocus
              autoComplete="username"
              value={username}
              onChange={(event) => setUsername(event.target.value)}
              placeholder="3–32 letters, numbers, . _ -"
              required
              minLength={3}
              maxLength={32}
            />
          </label>
          <label className="field">
            Display name <span className="field-hint">(optional)</span>
            <input
              value={displayName}
              onChange={(event) => setDisplayName(event.target.value)}
              placeholder="Shown in your workspace menu"
              maxLength={80}
            />
          </label>
          <label className="field">
            Contact email <span className="field-hint">(optional)</span>
            <input
              type="email"
              autoComplete="email"
              value={email}
              onChange={(event) => setEmail(event.target.value)}
              placeholder="you@example.edu"
              maxLength={160}
            />
          </label>
          <label className="field">
            Password
            <input
              type="password"
              autoComplete="new-password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              placeholder="At least 10 chars, upper + lower + number"
              required
              minLength={10}
              maxLength={128}
            />
          </label>

          <label className="consent-check">
            <input
              type="checkbox"
              checked={consent}
              disabled={pending}
              onChange={(event) => setConsent(event.target.checked)}
            />
            <span>
              <strong>I consent to personal data collection ({notice?.version || '2026-12-v1'}).</strong>{' '}
              Finetune Studio collects only the profile details entered above to protect my workspace and lets me erase my account and data at any time.
            </span>
          </label>

          <button className="button primary auth-full" disabled={pending || !username.trim() || !password || !consent}>
            <UserPlus size={15} /> {pending ? 'Creating account…' : 'Create account'}
          </button>
        </form>
      )}

      {methods?.oidc_enabled && (
        <>
          <div className="auth-divider"><span>or</span></div>
          <div className="auth-secondary">
            <a className="button auth-full" href="/auth/login">Continue with Keycloak SSO</a>
          </div>
        </>
      )}
    </div>
  );
}

export function PrivacyDialog({ close, onAccountDeleted }) {
  const [account, setAccount] = useState(null);
  const [currentPassword, setCurrentPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [deletePassword, setDeletePassword] = useState('');
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [pending, setPending] = useState(false);

  useEffect(() => {
    let active = true;
    api('/auth/account')
      .then((data) => { if (active) setAccount(data); })
      .catch((err) => { if (active) setError(err.message); });
    return () => { active = false; };
  }, []);

  async function updatePassword(event) {
    event.preventDefault();
    setPending(true);
    setError('');
    setMessage('');
    try {
      await api('/auth/password', {
        method: 'POST',
        data: { current_password: currentPassword, new_password: newPassword },
      });
      setCurrentPassword('');
      setNewPassword('');
      setMessage('Password updated. Other active sessions were signed out.');
    } catch (failure) {
      setError(failure.message);
    } finally {
      setPending(false);
    }
  }

  async function eraseAccount(event) {
    event.preventDefault();
    setPending(true);
    setError('');
    try {
      await api('/auth/account/delete', {
        method: 'POST',
        data: { password: deletePassword || null, confirm_erasure: true },
      });
      setSession(null);
      close();
      onAccountDeleted();
    } catch (failure) {
      setError(failure.message);
      setPending(false);
    }
  }

  return (
    <Dialog
      title="Privacy & Account Security"
      description="Inspect your protected profile, recorded consent history, password, and data erasure controls."
      close={close}
      wide
    >
      <Notice>{error}</Notice>
      {message && <Notice type="info">{message}</Notice>}

      {account && (
        <>
          <dl className="form-details">
            <div><dt>Username</dt><dd className="mono">{account.username || account.owner}</dd></div>
            <div><dt>Display name</dt><dd>{account.display_name}</dd></div>
            <div>
              <dt>Protected email</dt>
              <dd>{account.email_masked ? <span className="mono">{account.email_masked}</span> : 'Not provided'}</dd>
            </div>
            <div>
              <dt>Privacy consent</dt>
              <dd>
                {account.consent_version ? (
                  <><Status value="active" /> <span className="mono">{account.consent_version}</span> · <DateText value={account.consent_accepted_at} /></>
                ) : 'No registration consent recorded'}
              </dd>
            </div>
          </dl>

          {!!account.consents?.length && (
            <div className="privacy-section">
              <h3>Recorded consent audit trail</h3>
              <ul className="consent-log">
                {account.consents.slice(0, 6).map((item) => (
                  <li key={item.id}>
                    <span><strong>{item.scope}</strong> · <span className="mono">{item.consent_version}</span></span>
                    <span className="muted"><DateText value={item.recorded_at} /></span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {account.auth_type === 'password' && (
            <form className="privacy-section" onSubmit={updatePassword}>
              <h3><KeyRound size={15} style={{ verticalAlign: 'text-bottom' }} /> Change password</h3>
              <div className="field-grid">
                <label className="field">
                  Current password
                  <input type="password" value={currentPassword} onChange={(e) => setCurrentPassword(e.target.value)} required />
                </label>
                <label className="field">
                  New password
                  <input type="password" value={newPassword} onChange={(e) => setNewPassword(e.target.value)} minLength={10} required />
                </label>
              </div>
              <button className="button small" disabled={pending || !currentPassword || !newPassword}>Update password</button>
            </form>
          )}

          <form className="privacy-section" onSubmit={eraseAccount}>
            <h3><ShieldAlert size={15} style={{ verticalAlign: 'text-bottom', color: '#b42335' }} /> Delete account & erase personal data</h3>
            <p className="muted micro" style={{ marginBottom: 8 }}>
              Deletes your user record, saved profile data, active sessions, and queues purging of all projects, API keys, and paired devices.
            </p>
            {account.auth_type === 'password' && (
              <label className="field">
                Confirm password
                <input type="password" value={deletePassword} onChange={(e) => setDeletePassword(e.target.value)} required />
              </label>
            )}
            <button className="button danger small" disabled={pending || (account.auth_type === 'password' && !deletePassword)}>
              <Trash2 size={14} /> Permanently erase account
            </button>
          </form>
        </>
      )}

      <footer className="dialog-actions">
        <button className="button primary" type="button" onClick={close}>Close</button>
      </footer>
    </Dialog>
  );
}
