import { useState } from 'react';
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom';
import { ArrowDown, ArrowRight, ChevronRight, Database, Download, FolderPlus, Plus, Trash2, Workflow, Zap } from 'lucide-react';
import { api, useResource } from './api';
import { Crumbs, DateText, Dialog, Empty, Lane, Loading, Notice, PageTitle, RunTable, Status, TaskCard, TaskIcon } from './ui';
import { AddDataset } from './datasets';

function ProjectWizard({ catalog, initial, close }) {
  const [task, setTask] = useState(initial || null);
  const [step, setStep] = useState(initial ? 2 : 1);
  const [name, setName] = useState('');
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  const navigate = useNavigate();
  async function submit(event) {
    event.preventDefault();
    if (!task || !name.trim() || pending) return;
    setPending(true);
    setError('');
    try {
      const project = await api('/v1/projects', { method: 'POST', data: { task: task.id, name } });
      close();
      navigate('/projects/' + project.id);
    } catch (failure) {
      setError(failure.message);
      setPending(false);
    }
  }
  return <Dialog title="New project" description={step === 1 ? 'Choose the task you want to train a model for.' : 'Name your project and review its configuration.'}
    close={close} wide={step === 1}>
    <div className="wizard-steps"><span className={step === 1 ? 'current' : ''}>1. Task</span><ChevronRight size={14} />
      <span className={step === 2 ? 'current' : ''}>2. Configuration</span></div>
    {step === 1 ? <>
      <div className="wizard-grid" role="group" aria-label="Training tasks">
        {Object.values(catalog).map((item) => <button className={'choice ' + (task?.id === item.id ? 'chosen' : '')} key={item.id}
          type="button" onClick={() => setTask(item)} aria-pressed={task?.id === item.id}>
          <TaskIcon task={item.id} /><span><strong>{item.name}</strong><small>{item.model}</small></span>
        </button>)}
      </div>
      <footer className="dialog-actions"><button className="button" onClick={close}>Cancel</button>
        <button className="button primary" disabled={!task} onClick={() => setStep(2)}>Continue <ArrowRight size={16} /></button></footer>
    </> : <form onSubmit={submit}>
      <div className="choice chosen static"><TaskIcon task={task.id} /><span><strong>{task.name}</strong><small>{task.description}</small></span></div>
      <label className="field">Project name<input autoFocus value={name} onChange={(event) => setName(event.target.value)} required maxLength={80}
        placeholder="e.g. Support ticket routing" /></label>
      <dl className="form-details"><div><dt>Base model</dt><dd>{task.model}</dd></div><div><dt>Compute lane</dt><dd><Lane value={task.lane} /></dd></div>
        <div><dt>Default worker budget</dt><dd>{task.lane === 'gpu' ? '1 GPU · 10 GiB host RAM' : '2 CPU threads · 3 GiB host RAM'}</dd></div>
        <div><dt>Data format</dt><dd>{task.formats.join(' / ').toUpperCase()}</dd></div></dl>
      <a className="text-link" href={'/v1/tasks/' + task.id + '/template'}><Download size={15} /> Download data template</a>
      {!task.available && <Notice type="info">Prepare and enable the GPU preset before starting a training run.</Notice>}
      <Notice>{error}</Notice>
      <footer className="dialog-actions"><button className="button" type="button" onClick={() => setStep(1)}>Back</button>
        <button className="button primary" disabled={pending || !name.trim()}>{pending ? 'Creating…' : 'Create project'}</button></footer>
    </form>}
  </Dialog>;
}

function SetupPanel() {
  return <section className="setup-panel">
    <div className="setup-copy"><h2>From examples to an endpoint</h2>
      <p>Bring a dataset, fine-tune a model, and deploy it behind a private API.</p>
      <a className="button" href="#task-catalog">Explore tasks <ArrowDown size={15} /></a></div>
    <div className="setup-visual" aria-label="Dataset, then training, then a private endpoint">
      <div className="diagram-track">
        <div className="diagram-node"><span><Database size={18} strokeWidth={1.7} /></span><strong>Dataset</strong></div>
        <div className="diagram-connection"><ArrowRight size={14} /></div>
        <div className="diagram-node active"><span><Zap size={19} strokeWidth={1.7} /></span><strong>Training</strong></div>
        <div className="diagram-connection"><ArrowRight size={14} /></div>
        <div className="diagram-node"><span><Workflow size={18} strokeWidth={1.7} /></span><strong>Endpoint</strong></div>
      </div>
    </div>
  </section>;
}

export function Home({ catalog }) {
  const projects = useResource('/v1/projects', 5000);
  const [wizard, setWizard] = useState(null);
  return <>
    <PageTitle title="Projects" description="Manage your datasets, training runs, and model deployments."
      actions={<button className="button primary" onClick={() => setWizard(true)}><Plus size={17} /> New project</button>} />
    <Notice>{projects.error}</Notice>
    {!projects.data && !projects.error && <Loading />}
    {projects.data?.length === 0 && <SetupPanel />}
    {!!projects.data?.length && <section className="project-grid" aria-label="Your projects">
      {projects.data.map((item) => <Link key={item.id} to={'/projects/' + item.id} className="project-tile panel">
        <div className="card-top"><TaskIcon task={item.task} /><ChevronRight size={16} /></div>
        <h3>{item.name}</h3><p>{catalog[item.task]?.name}</p>
        <div className="project-counts"><span>{item.datasets} {item.datasets === 1 ? 'dataset' : 'datasets'}</span>
          <span>{item.runs} {item.runs === 1 ? 'run' : 'runs'}</span>
          <span>{item.endpoints} {item.endpoints === 1 ? 'endpoint' : 'endpoints'}</span></div>
      </Link>)}
    </section>}
    <section className="catalog-section" id="task-catalog">
      <header className="section-header"><div><h2>Task catalog</h2><p>Pick a task to start a project.</p></div><span className="catalog-count">{Object.keys(catalog).length} tasks</span></header>
      <div className="task-grid">{Object.values(catalog).map((task) => <TaskCard key={task.id} task={task} onClick={setWizard} />)}</div>
    </section>
    {wizard && <ProjectWizard catalog={catalog} initial={wizard === true ? null : wizard} close={() => setWizard(null)} />}
  </>;
}

export function EndpointTable({ endpoints, includeProject = false }) {
  if (!endpoints.length) return <Empty icon={Workflow} title="No endpoints yet">Publish a model from a successful training run.</Empty>;
  return <div className="table-wrap panel"><table><thead><tr><th>Endpoint</th>{includeProject && <th>Project</th>}
    <th>Active version</th><th>Revision</th><th><span className="sr-only">Open endpoint</span></th></tr></thead><tbody>
    {endpoints.map((item) => <tr key={item.id}><td><Link className="table-link" to={'/endpoints/' + item.id}>{item.name}</Link></td>
      {includeProject && <td>{item.project_name}</td>}<td className="mono muted">{item.version_id.slice(0, 12)}</td><td>{item.revision}</td>
      <td><Link className="icon-button" aria-label={'Open ' + item.name} to={'/endpoints/' + item.id}><ChevronRight size={16} /></Link></td></tr>)}
  </tbody></table></div>;
}

export function Project({ catalog }) {
  const { projectId } = useParams();
  const [params, setParams] = useSearchParams();
  const tab = ['datasets', 'runs', 'endpoints'].includes(params.get('tab')) ? params.get('tab') : 'datasets';
  const result = useResource('/v1/projects/' + projectId, 3000);
  const [add, setAdd] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  const navigate = useNavigate();
  const project = result.data;
  if (!project) return result.error ? <Notice>{result.error}</Notice> : <Loading />;
  const task = catalog[project.task];
  async function deleteProject() {
    if (pending) return;
    setPending(true);
    setError('');
    try {
      await api('/v1/projects/' + project.id, { method: 'DELETE' });
      navigate('/projects');
    } catch (failure) {
      setError(failure.message);
      setPending(false);
    }
  }
  return <>
    <Crumbs items={ [['Projects', '/projects'], [project.name]] } />
    <PageTitle title={project.name} description={task.name + ' · ' + task.model} icon={<TaskIcon task={task.id} size={22} />}
      actions={<><button className="button" onClick={() => { setError(''); setDeleting(true); }} aria-label="Delete project"><Trash2 size={16} /></button>
        <button className="button primary" onClick={() => setAdd(true)}><Plus size={16} /> Add dataset</button></>} />
    <div className="tabs" aria-label="Project views">
      {[['datasets', 'Datasets', project.datasets.length], ['runs', 'Training runs', project.jobs.length], ['endpoints', 'Endpoints', project.endpoints.length]]
        .map(([key, label, count]) => <button className={tab === key ? 'active' : ''} aria-current={tab === key ? 'page' : undefined}
          onClick={() => setParams(key === 'datasets' ? {} : { tab: key })} key={key}>{label} <span>{count}</span></button>)}
    </div>
    <Notice>{result.error}</Notice>
    {tab === 'datasets' && (project.datasets.length > 0 ? <div className="table-wrap panel">
      <table><thead><tr><th>Dataset</th><th>Status</th><th>Rows</th><th>Created</th><th><span className="sr-only">Open dataset</span></th></tr></thead><tbody>
        {project.datasets.map((entry) => <tr key={entry.id}><td><Link className="table-link" to={'/datasets/' + entry.id}>
          <Database size={16} />{entry.name}</Link></td><td><Status value={entry.status} /></td>
          <td>{entry.summary?.row_count ?? '—'}</td><td><DateText value={entry.created_at} /></td>
          <td><Link className="icon-button" aria-label={'Open ' + entry.name} to={'/datasets/' + entry.id}><ChevronRight size={17} /></Link></td></tr>)}
      </tbody></table></div> : <Empty icon={Database} title="Add your first dataset"
      action={<button className="button" onClick={() => setAdd(true)}><FolderPlus size={16} /> Add dataset</button>}>
      Upload your own examples or start with the sample dataset for {task.name.toLowerCase()}.</Empty>)}
    {tab === 'runs' && <RunTable rows={project.jobs} catalog={catalog} />}
    {tab === 'endpoints' && <EndpointTable endpoints={project.endpoints} />}
    {add && <AddDataset project={project} task={task} close={() => setAdd(false)} />}
    {deleting && <Dialog title="Delete project" description={'This will close all endpoints and queue deletion of data and models in ' + project.name + '.'}
      close={() => setDeleting(false)}><Notice>{error}</Notice><footer className="dialog-actions">
      <button className="button" onClick={() => setDeleting(false)}>Cancel</button>
      <button className="button danger" disabled={pending} onClick={deleteProject}>{pending ? 'Deleting…' : 'Delete project'}</button>
    </footer></Dialog>}
  </>;
}
