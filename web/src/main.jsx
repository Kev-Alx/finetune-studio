import '@fontsource-variable/geist';
import { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter, Link, NavLink, Route, Routes, useLocation } from 'react-router-dom';
import { ArrowUpRight, Cpu, FolderOpen, History, Layers3, LogOut, Monitor, ShieldCheck, Workflow } from 'lucide-react';
import { api, setSession, useResource } from './api';
import { Empty, Loading, Notice } from './ui';
import { AuthGate, PrivacyDialog } from './account';
import { Home, Project } from './projects';
import { Dataset } from './datasets';
import { Run, Runs } from './runs';
import { Endpoint, Endpoints } from './endpoints';
import { Devices, JoinDevice } from './devices';
import './styles.css';

const navigation = [
  { name: 'Projects', path: '/projects', icon: FolderOpen },
  { name: 'Training runs', path: '/runs', icon: History },
  { name: 'Endpoints', path: '/endpoints', icon: Workflow },
  { name: 'My Devices', path: '/devices', icon: Monitor },
];

function Brand() {
  return <Link className="brand" to="/"><span className="brand-mark"><Layers3 size={19} strokeWidth={2.25} /></span>
    <span>Finetune<span className="brand-secondary"> Studio</span></span></Link>;
}

function Layout({ user, signOut, openPrivacy, children }) {
  const location = useLocation();
  const section = navigation.find((item) => location.pathname.startsWith(item.path)) || navigation[0];
  const system = useResource('/v1/system', 5000).data;
  const [accountOpen, setAccountOpen] = useState(false);
  const label = system?.gpu?.state;
  const active = (lane) => system?.counts.filter((row) => row.lane === lane && row.status === 'running')
    .reduce((total, row) => total + row.count, 0) || 0;
  useEffect(() => { window.scrollTo(0, 0); }, [location.pathname]);
  return <div className="shell">
    <aside className="sidebar">
      <Brand />
      <div className="side-content"><span className="nav-label">Workspace</span><nav aria-label="Workspace navigation">
        {navigation.map(({ name, path, icon: Icon }) => <NavLink key={path} to={path}
          className={({ isActive }) => (isActive || (path === '/projects' && location.pathname === '/') ? 'selected' : '')}>
          <Icon size={17} strokeWidth={1.7} /> <span>{name}</span></NavLink>)}
      </nav></div>
      <div className="compute" aria-label="Compute status">
        <div className="compute-title"><Cpu size={15} /> Compute</div>
        <div><span className="compute-dot blue" /> CPU <span>{active('cpu') ? active('cpu') + ' running' : 'Idle'}</span></div>
        <div title={system?.gpu?.reason}><span className={'compute-dot ' + (['ready', 'running', 'serving'].includes(label) ? 'blue' : 'gray')} />
          GPU <span>{label ? label[0].toUpperCase() + label.slice(1) : '—'}</span></div>
      </div>
    </aside>
    <div className="workspace">
      <header className="topbar">
        <div className="top-context"><span>Workspace</span><span className="slash">/</span><strong>{section.name}</strong></div>
        <div className="top-actions">
          <a href="/openapi.json" target="_blank" rel="noreferrer">OpenAPI schema <ArrowUpRight size={14} /></a>
          <div className="account">
            <button type="button" className="avatar" aria-label="Account menu" aria-expanded={accountOpen}
              onClick={() => setAccountOpen(!accountOpen)}>{user.name.slice(0, 2).toUpperCase()}</button>
            {accountOpen && <div className="account-menu">
              <strong>{user.name}</strong>
              <button className="button small" onClick={() => { setAccountOpen(false); openPrivacy(); }}>
                <ShieldCheck size={14} /> Privacy & Account
              </button>
              <button className="button small" onClick={signOut}><LogOut size={14} /> Sign out</button>
            </div>}
          </div>
        </div>
      </header>
      <main className="content">{children}</main>
    </div>
  </div>;
}

function App() {
  const [user, setUser] = useState(undefined);
  const [error, setError] = useState('');
  const [privacyOpen, setPrivacyOpen] = useState(false);
  const taskData = useResource(user ? '/v1/tasks' : null);

  async function checkSession() {
    setError('');
    try {
      const session = await api('/auth/session');
      setSession(session);
      setUser(session);
    } catch (sessionError) {
      if (sessionError.status === 401) {
        setSession(null);
        setUser(null);
      } else {
        setUser(null);
        setError(sessionError.message);
      }
    }
  }

  useEffect(() => { checkSession(); }, []);

  async function signOut() {
    try {
      await api('/auth/logout', { method: 'POST' });
      setSession(null);
      setUser(null);
    } catch (logoutError) {
      setError(logoutError.message);
    }
  }

  if (user === undefined) return <div className="sign-in"><Brand /><Loading /></div>;
  if (!user) {
    return (
      <div className="sign-in">
        <Brand />
        <AuthGate onAuthenticated={(session) => setUser(session)} initialError={error} />
      </div>
    );
  }
  const catalog = Object.fromEntries((taskData.data || []).map((task) => [task.id, task]));
  return <Layout user={user} signOut={signOut} openPrivacy={() => setPrivacyOpen(true)}>
    <Notice>{error || taskData.error}</Notice>
    {!taskData.data ? <Loading /> : <Routes>
      <Route path="/" element={<Home catalog={catalog} />} />
      <Route path="/projects" element={<Home catalog={catalog} />} />
      <Route path="/projects/:projectId" element={<Project catalog={catalog} />} />
      <Route path="/datasets/:datasetId" element={<Dataset catalog={catalog} />} />
      <Route path="/runs" element={<Runs catalog={catalog} />} />
      <Route path="/runs/:jobId" element={<Run catalog={catalog} />} />
      <Route path="/endpoints" element={<Endpoints catalog={catalog} />} />
      <Route path="/devices" element={<Devices />} />
      <Route path="/endpoints/:endpointId" element={<Endpoint catalog={catalog} />} />
      <Route path="*" element={<Empty icon={FolderOpen} title="Page not found" action={<Link className="button" to="/">Return to projects</Link>} />} />
    </Routes>}
    {privacyOpen && <PrivacyDialog close={() => setPrivacyOpen(false)} onAccountDeleted={() => setUser(null)} />}
  </Layout>;
}

createRoot(document.getElementById('root')).render(
  <BrowserRouter><Routes><Route path="/join-compute" element={<JoinDevice />} />
    <Route path="*" element={<App />} /></Routes></BrowserRouter>,
);
