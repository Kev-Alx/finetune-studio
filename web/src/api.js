import { useCallback, useEffect, useState } from 'react';

let csrf = '';

export function setSession(session) {
  csrf = session?.csrf || '';
}

export async function api(path, options = {}) {
  const { method = 'GET', data, ...rest } = options;
  const headers = new Headers(rest.headers);
  if (method !== 'GET' && csrf) headers.set('X-CSRF-Token', csrf);
  let body = data;
  if (data !== undefined && !(data instanceof FormData)) {
    headers.set('Content-Type', 'application/json');
    body = JSON.stringify(data);
  }
  const response = await fetch(path, { ...rest, method, headers, body, credentials: 'same-origin' });
  if (response.status === 204) return null;
  const content = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(typeof content.detail === 'string' ? content.detail : 'The request could not be completed.');
    error.status = response.status;
    throw error;
  }
  return content;
}

export function useResource(path, interval = 0) {
  const [result, setResult] = useState({ path, data: null, error: null });
  const [revision, setRevision] = useState(0);
  const refresh = useCallback(() => setRevision((count) => count + 1), []);
  useEffect(() => {
    if (!path) return undefined;
    const controller = new AbortController();
    let timer;
    async function load() {
      try {
        const data = await api(path, { signal: controller.signal });
        if (!controller.signal.aborted) setResult({ path, data, error: null });
      } catch (error) {
        if (!controller.signal.aborted) {
          setResult((previous) => ({ path, data: previous.path === path ? previous.data : null, error: error.message }));
        }
      } finally {
        if (interval && !controller.signal.aborted) timer = window.setTimeout(load, interval);
      }
    }
    load();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [path, interval, revision]);
  return { ...(result.path === path ? result : { data: null, error: null }), refresh };
}

export function uploadFile(dataset, file) {
  const data = new FormData();
  data.append('file', file);
  return api('/v1/datasets/' + dataset + '/files', { method: 'POST', data });
}
