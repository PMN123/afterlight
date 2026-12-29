// Optional browser check. Uses only the saved, synthetic replay.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
const { chromium } = createRequire(import.meta.url)('playwright');
const browser = await chromium.launch({ headless: true });
try {
  const context = await browser.newContext({ offline: true });
  const page = await context.newPage();
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('request', r => { if (/^https?:/.test(r.url())) errors.push('Unexpected HTTP request'); });
  await page.goto(new URL('../index.html', import.meta.url).href);
  assert.equal(await page.locator('#raw').isVisible(), false);
  assert.equal(await page.locator('#phase option').count(), 24);
  await page.click('#compare');
  assert.match(await page.locator('#split').getAttribute('aria-valuetext'), /Patch Dark.*Original Lit/);
  await page.locator('#split').press('ArrowRight');
  assert.equal(await page.locator('#split').inputValue(), '51');
  await page.locator('#split').press('Escape');
  assert.equal(await page.locator('#divider').isHidden(), true);
  for (const mode of ['before', 'guard', 'fixed']) {
    await page.click('[data-mode="' + mode + '"]');
    assert.ok(await page.locator('#rows button').count());
  }
  await page.selectOption('#phase', '23');
  await page.selectOption('#budget', '2');
  await page.click('#run');
  assert.equal(await page.locator('#failure').isVisible(), false);
  assert.deepEqual(errors, []);
  console.log('Offline replay passed for three policies and the two-read control.');
} finally {
  await browser.close();
}
