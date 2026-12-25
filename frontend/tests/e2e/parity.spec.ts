import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { expect, test } from '@playwright/test';

/**
 * The claim this file defends: the number the browser shows is the number
 * Python computed. If it is not, every metric published about PharMatrix
 * describes a different model from the one visitors actually run.
 *
 * The fixture comes from `python -m experiments.parity_fixture`, which reads the
 * same decoder.onnx and embeddings.bin the page downloads. Scores are read from
 * the real interface rather than from a test-only hook, so what is verified is
 * the deployed path end to end.
 */
interface ParityPair {
  readonly left: string;
  readonly right: string;
  readonly leftName: string;
  readonly rightName: string;
  readonly logit: number;
  readonly score: number;
}

interface ParityFixture {
  readonly tolerance: number;
  readonly pairs: readonly ParityPair[];
}

const fixture = JSON.parse(
  readFileSync(fileURLToPath(new URL('../fixtures/parity.json', import.meta.url)), 'utf8'),
) as ParityFixture;

test('the browser reproduces every Python score', async ({ page }) => {
  const pageErrors: string[] = [];
  page.on('pageerror', (error) => pageErrors.push(error.message));

  await page.goto('./');
  await expect(page.getByTestId('model-status')).toBeVisible();

  for (const pair of fixture.pairs) {
    await page.getByTestId('left-drug-search').fill(pair.left);
    await page.getByTestId('left-drug').selectOption(pair.left);
    await page.getByTestId('right-drug-search').fill(pair.right);
    await page.getByTestId('right-drug').selectOption(pair.right);
    await page.getByTestId('predict').click();

    // Wait for the card to be showing THIS pair. Asserting only that a card is
    // visible would pass instantly on the previous iteration's card and read a
    // stale score, which is exactly what it did before this wait was added.
    const card = page.locator(`[data-testid="prediction"][data-pair="${pair.left}|${pair.right}"]`);
    await expect(card).toBeVisible();
    const shown = Number(await card.getByTestId('score-value').innerText());

    expect(
      Math.abs(shown - pair.score),
      `${pair.leftName} + ${pair.rightName}: browser ${shown} vs python ${pair.score}`,
    ).toBeLessThanOrEqual(fixture.tolerance);
  }

  expect(pageErrors, pageErrors.join('\n')).toEqual([]);
});

test('ranking scores every other drug at request time', async ({ page }) => {
  const pair = fixture.pairs[0]!;
  await page.goto('./');
  await expect(page.getByTestId('model-status')).toBeVisible();

  await page.getByTestId('left-drug-search').fill(pair.left);
  await page.getByTestId('left-drug').selectOption(pair.left);
  await page.getByTestId('rank').click();

  await expect(page.getByTestId('ranked')).toBeVisible();
  const items = page.locator('.ranked-list__item');
  await expect(items).toHaveCount(25);

  // Scores must come back in descending order, which is only meaningful if the
  // ranking was computed rather than read from a fixed table.
  const values = await page.getByTestId('score-value').allInnerTexts();
  const ranked = values.slice(-25).map(Number);
  const sorted = [...ranked].sort((a, b) => b - a);
  expect(ranked).toEqual(sorted);
});
