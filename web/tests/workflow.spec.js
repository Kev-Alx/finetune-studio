import { expect, test } from '@playwright/test';

async function ensureSignedIn(page) {
  await page.goto('/');
  const heading = page.getByRole('heading', { name: 'Sign in to Finetune Studio' });
  if (await heading.isVisible({ timeout: 3000 }).catch(() => false)) {
    const unique = 'wf_' + String(Date.now()).slice(-6);
    await page.getByRole('tab', { name: 'Create account' }).click();
    await page.getByLabel('Username').fill(unique);
    await page.getByLabel('Password', { exact: true }).fill('WorkflowPass2026!');
    await page.getByRole('checkbox', { name: /I consent to personal data collection/ }).check();
    await page.getByRole('button', { name: 'Create account' }).click();
  }
  await expect(page.getByRole('heading', { name: 'Projects', exact: true })).toBeVisible();
}

test('train, publish, predict and revoke a key from the browser', async ({ page, request }) => {
  await page.addInitScript(() => Object.defineProperty(crypto, 'randomUUID', { value: undefined }));
  await ensureSignedIn(page);
  await expect(page.locator('.task-card')).toHaveCount(9);
  if (process.env.TUNE_SCREENSHOT) await page.screenshot({ path: process.env.TUNE_SCREENSHOT, fullPage: true });
  await page.getByRole('button', { name: 'New project', exact: true }).click();
  await page.getByRole('dialog').getByRole('button', { name: /Tabular Classification/ }).click();
  await page.getByRole('button', { name: 'Continue', exact: true }).click();
  const name = 'Browser workflow ' + Date.now();
  await page.getByLabel('Project name').fill(name);
  await page.getByRole('button', { name: 'Create project', exact: true }).click();
  await expect(page.getByRole('heading', { name, exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Add dataset', exact: true }).first().click();
  await page.getByRole('button', { name: 'Use sample dataset' }).click();
  await expect(page.getByRole('heading', { name: 'Data preview' })).toBeVisible({ timeout: 25_000 });
  await expect(page.getByLabel('monthly_usage', { exact: true })).toHaveValue('numeric');
  await page.getByRole('button', { name: 'Validate dataset' }).click();
  await expect(page.getByRole('heading', { name: 'Dataset summary' })).toBeVisible({ timeout: 25_000 });
  await page.getByRole('button', { name: 'Start training' }).click();
  const presets = page.getByRole('radiogroup', { name: 'Training preset' });
  await expect(presets.getByRole('radio')).toHaveCount(3);
  await expect(presets.getByRole('radio', { name: /Balanced/ })).toBeChecked();
  await presets.getByRole('radio', { name: /Performance/ }).check();
  await page.getByRole('button', { name: 'Queue training' }).click();
  await expect(page.getByRole('heading', { name: 'Evaluation', exact: true })).toBeVisible({ timeout: 45_000 });
  await expect(page.getByText('Macro F1', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Publish model' }).click();
  await page.getByLabel('Endpoint name').fill('Churn endpoint');
  await page.getByRole('button', { name: 'Publish endpoint' }).click();
  await expect(page.getByRole('heading', { name: 'Churn endpoint' })).toBeVisible();
  await page.getByRole('button', { name: 'Run prediction' }).click();
  const output = page.getByLabel('Prediction result');
  await expect(output).toContainText('"model_version_id"', { timeout: 20_000 });
  const result = JSON.parse(await output.textContent());
  expect(result.score).toBeGreaterThanOrEqual(0);
  expect(result.inference_device).toBe('cpu');

  await page.getByRole('button', { name: 'API keys', exact: true }).click();
  await page.getByRole('button', { name: 'New API key' }).click();
  await page.getByLabel('Key name').fill('Browser test key');
  await page.getByRole('button', { name: 'Create key', exact: true }).click();
  await expect(page.getByRole('dialog', { name: 'Copy your API key' })).toBeVisible();
  const auth = 'Bearer ' + await page.locator('.secret-wrap code').textContent();
  await page.getByRole('button', { name: 'Done', exact: true }).click();
  const endpointId = new URL(page.url()).pathname.split('/').at(-1);
  const predict = '/v1/endpoints/' + endpointId + '/predict';
  const options = { headers: { Authorization: auth }, data: { features: { monthly_usage: 30, plan: 'unseen' } } };
  const response = await request.post(predict, options);
  expect(response.status()).toBe(200);
  expect((await response.json()).model_version_id).toBe(result.model_version_id);
  await page.getByRole('button', { name: 'Revoke', exact: true }).click();
  await page.getByRole('button', { name: 'Revoke key' }).click();
  await expect(page.getByText('Revoked', { exact: true })).toBeVisible();
  expect((await request.post(predict, options)).status()).toBe(401);
});

test('workspace navigation and task wizard fit on a small viewport', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 780 });
  await ensureSignedIn(page);
  await page.getByRole('button', { name: 'New project', exact: true }).click();
  await expect(page.getByRole('dialog', { name: 'New project' })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.keyboard.press('Escape');
  await page.getByRole('navigation', { name: 'Workspace navigation' }).getByRole('link', { name: 'Training runs' }).click();
  await expect(page.getByRole('heading', { name: 'Training runs', exact: true })).toBeVisible();
});

test('phone and tablet contribute validation scores to one training run', async ({ page, browser }) => {
  await ensureSignedIn(page);
  await page.getByRole('button', { name: 'New project', exact: true }).click();
  await page.getByRole('dialog').getByRole('button', { name: /Tabular Classification/ }).click();
  await page.getByRole('button', { name: 'Continue', exact: true }).click();
  const project = 'Compute pairing ' + Date.now();
  await page.getByLabel('Project name').fill(project);
  await page.getByRole('button', { name: 'Create project', exact: true }).click();
  await expect(page.getByRole('heading', { name: project, exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Add dataset', exact: true }).first().click();
  await page.getByRole('button', { name: 'Use sample dataset' }).click();
  await expect(page.getByRole('heading', { name: 'Data preview' })).toBeVisible({ timeout: 25_000 });
  await page.getByRole('button', { name: 'Validate dataset' }).click();
  await expect(page.getByRole('heading', { name: 'Dataset summary' })).toBeVisible({ timeout: 25_000 });
  const datasetUrl = page.url();

  const contexts = [];
  try {
    await page.getByRole('link', { name: 'My Devices' }).click();
    const clients = [];
    for (const [name, width, height] of [['Demo phone', 390, 844], ['Demo tablet', 820, 1180]]) {
      await page.getByRole('button', { name: 'Add device' }).click();
      await page.getByLabel('Device name').fill(name);
      await page.getByRole('combobox', { name: 'Project', exact: true }).selectOption({ label: project });
      await page.getByRole('button', { name: 'Create pairing code' }).click();
      await expect(page.getByRole('img', { name: 'Scan to pair this phone or browser' })).toBeVisible();
      const link = await page.getByLabel('Pairing link').inputValue();
      await page.getByRole('button', { name: 'Done' }).click();

      const context = await browser.newContext({ viewport: { width, height }, isMobile: true, hasTouch: true });
      contexts.push(context);
      const device = await context.newPage();
      await device.goto(link);
      await device.getByRole('button', { name: 'Pair and start' }).click();
      await expect(device.getByRole('heading', { name, exact: true })).toBeVisible();
      await expect(device.getByText('Connected · waiting for validation work')).toBeVisible();
      clients.push(device);
    }

    await page.goto(datasetUrl);
    await page.getByRole('button', { name: 'Start training' }).click();
    await page.getByRole('radio', { name: /Performance/ }).check();
    await page.getByRole('checkbox', { name: /Allow paired devices for this run/ }).check();
    await page.getByRole('button', { name: 'Queue training' }).click();
    await expect(page.getByRole('heading', { name: 'Distributed candidates' })).toBeVisible({ timeout: 25_000 });
    for (const device of clients) {
      await expect(device.getByText(/^[1-5] scores? submitted in this session$/)).toBeVisible({ timeout: 40_000 });
    }
    await expect(page.getByText(/Demo phone · Attempt/).first()).toBeVisible();
    await expect(page.getByText(/Demo tablet · Attempt/).first()).toBeVisible();
    await expect(page.getByRole('heading', { name: 'Evaluation', exact: true })).toBeVisible({ timeout: 40_000 });
  } finally {
    await Promise.all(contexts.map((context) => context.close()));
  }
});
