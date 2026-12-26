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

test('a prediction states what the score means at the real base rate', async ({ page }) => {
  const response = await page.request.get('./model/evaluation.json');
  const evaluation = (await response.json()) as {
    observed_base_rate: number;
    evaluation_base_rate: number;
  };
  // The whole point of showing this: the two rates must actually differ.
  expect(evaluation.evaluation_base_rate).toBeGreaterThan(evaluation.observed_base_rate * 5);

  await page.goto('./');
  await expect(page.getByTestId('model-status')).toBeVisible();

  const first = await page.locator('[data-testid="left-drug"] option').first().getAttribute('value');
  const second = await page
    .locator('[data-testid="right-drug"] option')
    .nth(1)
    .getAttribute('value');
  await page.getByTestId('left-drug').selectOption(first!);
  await page.getByTestId('right-drug').selectOption(second!);
  await page.getByTestId('predict').click();

  await expect(page.getByTestId('prediction')).toBeVisible();
  await expect(page.getByTestId('base-rate')).toContainText('50% prevalence');

  // The adjusted figure must be strictly lower than the raw score, since the
  // real rate is far below the evaluation rate. If it were ever higher, the
  // correction would be applied the wrong way round.
  const raw = Number(await page.getByTestId('score-value').first().innerText());
  const adjustedText = await page.getByTestId('adjusted-score').innerText();
  const adjusted = Number(adjustedText.replace('%', '')) / 100;
  expect(adjusted).toBeLessThan(raw);
});

test('graph evidence is never presented as the reason for the score', async ({ page }) => {
  await page.goto('/');
  await page.getByTestId('model-status').waitFor({ timeout: 60_000 });

  await page.getByTestId('left-drug-search').fill('DB00945');
  await page.getByTestId('left-drug').selectOption('DB00945');
  await page.getByTestId('right-drug-search').fill('DB06605');
  await page.getByTestId('right-drug').selectOption('DB06605');
  await page.getByTestId('predict').click();
  await page.locator('[data-pair="DB00945|DB06605"]').waitFor({ timeout: 60_000 });

  const caveat = page.getByTestId('evidence-caveat');
  await expect(caveat).toBeVisible();

  // The measured correlation is 0.076. The panel must state that the evidence
  // does not account for the score, and must not claim causation.
  const text = (await caveat.innerText()).toLowerCase();
  expect(text).toContain('not why');
  expect(text).not.toContain('because');
  expect(text).not.toMatch(/explains the (score|prediction)/);

  // The stated correlation comes from the exported audit, not from the page.
  expect(text).toMatch(/0\.\d{3}/);

  // Aspirin and apixaban share CYP2C9 and several bleeding-related side
  // effects. An empty panel here means the evidence table and the drug order
  // disagree: a table built over a different drug list still indexes cleanly
  // and returns another drug's neighbours. That shipped once, and the earlier
  // version of this test did not catch it.
  await expect(page.getByTestId('evidence-empty')).toHaveCount(0);
  const items = page.locator('.evidence__item');
  expect(await items.count()).toBeGreaterThan(0);

  // Names must be readable, not raw UMLS CUIs or Entrez ids.
  const first = (await items.first().innerText()).trim();
  expect(first).not.toMatch(/^C\d{7}\b/);
});
