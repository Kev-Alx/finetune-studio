import { expect, test } from '@playwright/test';
import { writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const shotDir = process.env.TUNE_SHOT_DIR || '';
const demoCsvPath = resolve(dirname(fileURLToPath(import.meta.url)), '../../data/customer-activity-demo.csv');

test('multi-user registration (kevin_ndhu) with consent, SSH server enrollment, PII guard, training, and isolation', async ({ page, browser }) => {
  const unique = String(Date.now()).slice(-4);
  const userA = 'kevin_ndhu';
  const userB = 'peer_' + unique;
  const passA = 'NdhuSecure2026!';
  const passB = 'PeerSecure2026!';

  // 1. Unauthenticated visitor must pass identity check (Sign in / Create account)
  await page.goto('/');
  await expect(page.getByRole('heading', { name: 'Sign in to Finetune Studio' })).toBeVisible();

  // 2. Switch to Create account and verify mandatory consent before registration
  await page.getByRole('tab', { name: 'Create account' }).click();
  await page.getByLabel('Username').fill(userA);
  await page.getByLabel(/Display name/).fill('Kevin NDHU');
  await page.getByLabel(/Contact email/).fill('kevin@ndhu.edu.tw');
  await page.getByLabel('Password', { exact: true }).fill(passA);

  const createBtn = page.getByRole('button', { name: 'Create account' });
  await expect(createBtn).toBeDisabled();
  await page.getByRole('checkbox', { name: /I consent to personal data collection/ }).check();
  await expect(createBtn).toBeEnabled();

  if (shotDir) {
    await page.screenshot({ path: join(shotDir, 'screen-register-consent.png'), fullPage: true });
  }

  await createBtn.click();
  await expect(page.getByRole('heading', { name: 'Projects', exact: true })).toBeVisible();

  // 3. Inspect Privacy & Account Security dialog (masked email + recorded consent audit trail)
  await page.getByRole('button', { name: 'Account menu' }).click();
  await page.getByRole('button', { name: /Privacy & Account/ }).click();
  await expect(page.getByRole('dialog', { name: 'Privacy & Account Security' })).toBeVisible();
  await expect(page.getByText('k***n@ndhu.edu.tw')).toBeVisible();
  await expect(page.getByText('account_registration')).toBeVisible();

  if (shotDir) {
    await page.screenshot({ path: join(shotDir, 'screen-privacy-account.png') });
  }
  await page.getByRole('button', { name: 'Close', exact: true }).click();

  // 4. Create project and enroll a Remote Server over SSH (134.208.3.83:22481)
  await page.getByRole('button', { name: 'New project', exact: true }).click();
  await page.getByRole('dialog').getByRole('button', { name: /Tabular Classification/ }).click();
  await page.getByRole('button', { name: 'Continue', exact: true }).click();
  const projectName = 'Customer activity demo';
  await page.getByLabel('Project name').fill(projectName);
  await page.getByRole('button', { name: 'Create project', exact: true }).click();
  await expect(page.getByRole('heading', { name: projectName, exact: true })).toBeVisible();

  await page.getByRole('link', { name: 'My Devices' }).click();
  await page.getByRole('button', { name: 'Add device' }).click();
  await page.getByLabel('Device name').fill('NDHU SSH Server');
  await page.getByLabel('Device type').selectOption('ssh');
  await page.getByLabel('SSH host / IP').fill('134.208.3.83');
  await page.getByLabel('SSH port').fill('22481');
  await page.getByLabel('SSH username').fill('kevin');
  await page.getByRole('button', { name: 'Create pairing code' }).click();
  await expect(page.getByText('kevin@134.208.3.83:22481', { exact: true })).toBeVisible();
  await expect(page.getByText(/ssh -p 22481/)).toBeVisible();
  if (shotDir) {
    await page.screenshot({ path: join(shotDir, 'screen-ssh-server.png') });
  }
  await page.getByRole('button', { name: 'Done' }).click();
  await expect(page.getByText('ssh://kevin@134.208.3.83:22481')).toBeVisible();

  // 5. Return to project, upload clean dataset with explicit consent -> PII check passes -> train -> publish
  await page.getByRole('link', { name: 'Projects' }).click();
  await page.getByRole('link', { name: new RegExp(projectName) }).click();
  await page.getByRole('button', { name: 'Add dataset', exact: true }).first().click();
  await page.getByLabel('Dataset name').fill('Customer activity (clean)');
  await page.getByLabel('Dataset files').setInputFiles(demoCsvPath);
  const previewBtn = page.getByRole('button', { name: /Preview dataset/ });
  await expect(previewBtn).toBeDisabled();
  await page.getByRole('checkbox', { name: /Personal data consent/ }).check();
  await expect(previewBtn).toBeEnabled();
  await previewBtn.click();

  await expect(page.getByRole('heading', { name: 'Data preview' })).toBeVisible({ timeout: 25_000 });
  await expect(page.getByText(/PII disclosure check passed/)).toBeVisible();
  if (shotDir) {
    await page.screenshot({ path: join(shotDir, 'screen-dataset-pii-clean.png') });
  }

  await page.getByRole('button', { name: 'Validate dataset' }).click();
  await expect(page.getByRole('heading', { name: 'Dataset summary' })).toBeVisible({ timeout: 25_000 });
  await page.getByRole('button', { name: 'Start training' }).click();
  await page.getByRole('radio', { name: /Light/ }).check();
  await page.getByRole('button', { name: 'Queue training' }).click();
  await expect(page.getByRole('heading', { name: 'Evaluation', exact: true })).toBeVisible({ timeout: 40_000 });
  await page.getByRole('button', { name: 'Publish model' }).click();
  await page.getByLabel('Endpoint name').fill('Customer activity API');
  await page.getByRole('button', { name: 'Publish endpoint' }).click();
  await expect(page.getByRole('heading', { name: 'Customer activity API' })).toBeVisible();
  await page.getByRole('button', { name: 'Run prediction' }).click();
  await expect(page.getByLabel('Prediction result')).toContainText('"model_version_id"');

  // 6. Verify PII warning banner on synthetic CSV with email/phone
  const piiCsvPath = join(tmpdir(), `synthetic-pii-${unique}.csv`);
  const rows = [
    'monthly_usage,plan,contact_email,phone_number,target',
    ...Array.from({ length: 18 }, (_, i) =>
      `${10 + i * 3},${i % 2 ? 'pro' : 'basic'},user${i}@example.org,0912-345-${String(100 + i)},${i >= 9 ? 'active' : 'inactive'}`
    ),
  ];
  writeFileSync(piiCsvPath, rows.join('\n') + '\n', 'utf-8');
  await page.getByRole('link', { name: 'Projects' }).click();
  await page.getByRole('link', { name: new RegExp(projectName) }).click();
  await page.getByRole('button', { name: 'Add dataset', exact: true }).first().click();
  await page.getByLabel('Dataset name').fill('Synthetic PII guard test');
  await page.getByLabel('Dataset files').setInputFiles(piiCsvPath);
  await page.getByRole('checkbox', { name: /Personal data consent/ }).check();
  await page.getByRole('button', { name: /Preview dataset/ }).click();
  await expect(page.getByRole('heading', { name: 'Data preview' })).toBeVisible({ timeout: 25_000 });
  await expect(page.getByText(/PII disclosure check flagged/)).toBeVisible();
  if (shotDir) {
    await page.screenshot({ path: join(shotDir, 'screen-dataset-pii-warning.png') });
  }

  // 7. Sign out and verify password login works back into Kevin's workspace
  await page.getByRole('button', { name: 'Account menu' }).click();
  await page.getByRole('button', { name: 'Sign out' }).click();
  await expect(page.getByRole('heading', { name: 'Sign in to Finetune Studio' })).toBeVisible();
  await page.getByLabel('Username').fill(userA);
  await page.getByLabel('Password', { exact: true }).fill(passA);
  await page.getByRole('button', { name: 'Sign in with password' }).click();
  await expect(page.getByText(projectName)).toBeVisible();

  // 8. Second registered user in isolated context cannot see Kevin's project or SSH server
  const ctxB = await browser.newContext({ viewport: { width: 1280, height: 820 } });
  try {
    const pageB = await ctxB.newPage();
    await pageB.goto('/');
    await pageB.getByRole('tab', { name: 'Create account' }).click();
    await pageB.getByLabel('Username').fill(userB);
    await pageB.getByLabel('Password', { exact: true }).fill(passB);
    await pageB.getByRole('checkbox', { name: /I consent to personal data collection/ }).check();
    await pageB.getByRole('button', { name: 'Create account' }).click();
    await expect(pageB.getByRole('heading', { name: 'Projects', exact: true })).toBeVisible();
    await expect(pageB.getByText(projectName)).toHaveCount(0);
    await pageB.getByRole('link', { name: 'My Devices' }).click();
    await expect(pageB.getByText('NDHU SSH Server')).toHaveCount(0);
  } finally {
    await ctxB.close();
  }
});
