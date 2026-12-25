import { expect, test } from '@playwright/test';

/**
 * Safety-critical interface guarantees. These are requirements, not polish: a
 * visitor must not be able to read a score as clinical guidance, and must be
 * told when a score falls outside what was measured.
 */

test('the disclaimer is present before any prediction', async ({ page }) => {
  await page.goto('./');

  const disclaimer = page.getByTestId('disclaimer');
  await expect(disclaimer).toBeVisible();
  await expect(disclaimer).toContainText('not medical advice');
  await expect(disclaimer).toContainText('computational hypotheses');
});

test('the interface never labels a pair safe or unsafe', async ({ page }) => {
  await page.goto('./');
  await expect(page.getByTestId('model-status')).toBeVisible();

  const body = (await page.locator('body').innerText()).toLowerCase();
  for (const forbidden of ['is safe', 'no interaction', 'high risk', 'low risk', 'contraindicated']) {
    expect(body, `the page must not assert "${forbidden}"`).not.toContain(forbidden);
  }
});

test('a drug outside the training set is flagged on its prediction', async ({ page }) => {
  await page.goto('./');
  await expect(page.getByTestId('model-status')).toBeVisible();

  // Options for unevaluated drugs are marked in the list itself.
  const unevaluated = page.locator('[data-testid="left-drug"] option', {
    hasText: '(not evaluated)',
  });
  await expect(unevaluated.first()).toHaveCount(1);

  const value = await unevaluated.first().getAttribute('value');
  expect(value).toBeTruthy();

  await page.getByTestId('left-drug').selectOption(value!);
  const other = await page
    .locator('[data-testid="right-drug"] option')
    .first()
    .getAttribute('value');
  await page.getByTestId('right-drug').selectOption(other!);
  await page.getByTestId('predict').click();

  await expect(page.getByTestId('outside-population')).toBeVisible();
  await expect(page.getByTestId('outside-population')).toContainText(
    'not supported by any measurement',
  );
});

test('the published AUROC comes from the exported evaluation file', async ({ page }) => {
  const response = await page.request.get('./model/evaluation.json');
  const evaluation = (await response.json()) as { test_auroc: number };

  await page.goto('./');
  await expect(page.getByTestId('model-status')).toContainText(evaluation.test_auroc.toFixed(4));
});
