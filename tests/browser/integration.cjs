// Browser integration checks of the demo app (README in this folder). Interface tests only.
//   8501: the app offline (VISUALDOC_LIVE=0, VISUALDOC_DEVICE=off): keyword search, no answers.
//   8502: the live code path against fake_openai.py, a MOCK server: its answers are scripted and never demo material.
// node tests/browser/integration.cjs [OUT_DIR]   (screenshots and results.json go to OUT_DIR)
const { chromium } = require('playwright');
const fs = require('fs');
const os = require('os');
const path = require('path');
(async () => {
const OUT = process.argv[2] || fs.mkdtempSync(path.join(os.tmpdir(), 'visualdoc-browser-'));
fs.mkdirSync(path.join(OUT, 'shots'), { recursive: true });
process.chdir(OUT);
const results = [];
const check = (name, ok, detail = '') => { results.push({ name, ok: !!ok, detail }); console.log(`${ok ? 'PASS' : 'FAIL'} ${name}${detail ? ' :: ' + detail : ''}`); };
const PDFS = path.resolve(__dirname, '..', '..');

async function open(port) {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors = [];
  page.on('pageerror', e => errors.push(String(e)));
  await page.goto(`http://127.0.0.1:${port}`);
  await page.waitForSelector('.st-key-chat_input textarea', { timeout: 90000 });
  return { browser, page, errors };
}
const turns = page => page.locator('[class*="st-key-bot-"]').count();
async function idle(page) {
  await page.waitForTimeout(800);
  await page.waitForFunction(() => !document.querySelector('[class*="st-key-stop-"]') &&
    !document.querySelector('[data-testid="stStatusWidget"]'), null, { timeout: 120000 });
  await page.waitForTimeout(800);
}
async function ask(page, text) {
  const before = await turns(page);
  await page.locator('.st-key-chat_input textarea').fill(text);
  await page.keyboard.press('Enter');
  await page.waitForFunction(n => document.querySelectorAll('[class*="st-key-bot-"]').length > n, before, { timeout: 120000 });
  await idle(page);
  return page.locator('[class*="st-key-bot-"]').last().innerText();
}
const exceptions = page => page.locator('[data-testid="stException"]').count();
const viewerLabel = async page => (await page.locator('body').innerText()).match(/Page \d+ of \d+/)?.[0];

// ---------------- offline ----------------
{
  const { browser, page, errors } = await open(8501);
  const docs = await page.locator('[class*="st-key-doc-"]').count();
  check('offline: three sample filings listed', docs === 3, `${docs}`);
  await page.locator('.st-key-doc-mattel_2024_q4_release button').filter({ visible: true }).first().click(); await idle(page);
  await page.getByRole('button', { name: /fourth-quarter 2024 net sales/ }).click();
  await page.waitForFunction(() => document.querySelectorAll('[class*="st-key-bot-"]').length > 0, null, { timeout: 60000 });
  await idle(page);
  let t = await page.locator('[class*="st-key-bot-"]').last().innerText();
  check('offline: suggestion gives a labelled placeholder, not an answer', /Offline mode: no answer generated/.test(t), t.slice(0, 120).replace(/\n/g, ' '));
  const pagesRead = t.match(/Page \d+/g) || [];
  check('offline: BM25 pages for Q1 shown', pagesRead.length >= 1, pagesRead.join(','));
  await page.screenshot({ path: 'shots/offline_q1.png' });
  t = await ask(page, 'How did that compare with 2023?');
  check('offline: follow-up asked as typed (no rewrite offline)', !/Question searched/.test(t));
  await page.locator('.st-key-workflow').getByText('Deep analysis').click(); await idle(page);
  t = await ask(page, 'What share of full-year 2024 net sales came from North America?');
  check('offline: Deep analysis placeholder', /Offline mode/.test(t));
  await page.locator('.st-key-workflow').getByText('Quick answer').click(); await idle(page);
  check('offline: three turns in the Mattel thread', (await turns(page)) === 3);
  // viewer
  await page.locator('.st-key-view_next button').filter({ visible: true }).first().click(); await idle(page);
  const afterNext = await viewerLabel(page);
  await page.locator('.st-key-view_page input').filter({ visible: true }).first().fill('5'); await page.keyboard.press('Enter'); await idle(page);
  const afterJump = await viewerLabel(page);
  await page.locator('.st-key-view_prev button').filter({ visible: true }).first().click(); await idle(page);
  const afterPrev = await viewerLabel(page);
  check('offline: viewer next / jump / previous', /Page \d+ of 20/.test(afterNext) && afterJump === 'Page 5 of 20' && afterPrev === 'Page 4 of 20', `${afterNext} → ${afterJump} → ${afterPrev}`);
  await page.locator('.st-key-view_zoom').getByText('200%').click(); await idle(page);
  check('offline: zoom 200% without error', (await exceptions(page)) === 0);
  // Wait for the new PDF to finish OCR before counting its conversation turns.
  await page.locator('.st-key-doc-starbucks_fy2024_ar button').filter({ visible: true }).first().click(); await idle(page);
  await page.getByText(/^Page \d+.* of 109\b/).first().waitFor({ timeout: 120000 });
  const sbux = await turns(page);
  await page.locator('.st-key-doc-mattel_2024_q4_release button').filter({ visible: true }).first().click(); await idle(page);
  await page.getByText(/^Page \d+.* of 20\b/).first().waitFor({ timeout: 120000 });
  const back = await turns(page);
  check('offline: each document keeps its own conversation', sbux === 0 && back === 3, `starbucks ${sbux}, mattel ${back}`);
  await page.locator('.st-key-new_chat button').filter({ visible: true }).first().click(); await idle(page);
  check('offline: New conversation clears this thread', (await turns(page)) === 0);
  // upload a scanned PDF, then an invalid one
  await page.locator('.st-key-upload input[type=file]').setInputFiles(`${PDFS}/resources/demo/harbor_demo.pdf`);
  await page.waitForSelector('[class*="st-key-doc-up-"]', { timeout: 180000 }); await idle(page);
  t = await ask(page, 'Which region has the longer bar in the distribution chart?');
  check('offline: uploaded scanned PDF is searchable', /Offline mode/.test(t) && /Page 3\b/.test(t), (t.match(/Page \d+/g) || []).join(','));
  await page.screenshot({ path: 'shots/offline_upload.png' });
  fs.writeFileSync(path.join(OUT, 'not_a_pdf.pdf'), 'this is not a PDF');
  await page.locator('.st-key-upload input[type=file]').setInputFiles(path.join(OUT, 'not_a_pdf.pdf'));
  await page.waitForTimeout(4000); await idle(page);
  const body = await page.locator('body').innerText();
  const alert = (await page.locator('[data-testid="stAlert"]').allInnerTexts()).join(' | ');
  check('offline: an invalid PDF is refused with a plain message', alert.length > 0 && (await exceptions(page)) === 0, alert.slice(0, 160).replace(/\n/g, ' '));
  await page.screenshot({ path: 'shots/offline_invalid.png' });
  check('offline: no Streamlit exception or page error', (await exceptions(page)) === 0 && errors.length === 0, errors.join(' | ').slice(0, 200));
  await browser.close();
}

// ---------------- mock API ----------------
{
  const { browser, page, errors } = await open(8502);
  await page.locator('.st-key-doc-mattel_2024_q4_release button').filter({ visible: true }).first().click(); await idle(page);
  let t = await ask(page, "What were Mattel's net sales for the full year 2024?");
  check('mock: answer with a page citation chip', /\$5,380 million/.test(t) && (await page.locator('[class*="st-key-cite-"]').count()) > 0, t.slice(0, 140).replace(/\n/g, ' '));
  const chip = page.locator('[class*="st-key-cite-"] button').first();
  const cited = (await chip.innerText()).match(/\d+/)?.[0];
  await chip.click(); await idle(page);
  check('mock: citation opens the cited page in the viewer', (await viewerLabel(page)) === `Page ${cited} of 20`, `${await viewerLabel(page)} (cited ${cited})`);
  check('mock: highlight marker on the cited source', (await page.locator('[class*="st-key-cite-"] [data-testid="stIconMaterial"]').count()) > 0);
  await page.screenshot({ path: 'shots/mock_citation.png' });
  t = await ask(page, 'How did that compare with 2023?');
  await page.getByText('View evidence').last().click(); await idle(page);
  t = await page.locator('[class*="st-key-bot-"]').last().innerText();
  check('mock: follow-up rewritten before search', /Question searched: How did Mattel's full-year 2024 net sales compare with 2023\?/.test(t));
  t = await ask(page, "What was Mattel's share price at the end of 2024?");
  check('mock: abstention shown as such', /couldn.t find this/i.test(t) && !/\$\d[\d,]*\s*(million|billion)/.test(t), t.slice(0, 140).replace(/\n/g, ' '));
  t = await ask(page, 'MOCK-BADYEAR What were the net sales for the full year 2024?');
  await page.getByText('View evidence').last().click(); await idle(page);
  t = await page.locator('[class*="st-key-bot-"]').last().innerText();
  const captions = (await page.locator('[class*="st-key-bot-"]').last().locator('[data-testid="stCaptionContainer"]').allInnerTexts()).join(' | ');
  check('mock: wrong-year reply withheld, verified answer shown', /\$5,380 million/.test(t) && !/2023 figure/.test(t) && /another year: 5380 to 2023/.test(t), t.replace(/\n/g, ' ').slice(0, 400));
  await page.screenshot({ path: 'shots/mock_badyear.png' });
  t = await ask(page, 'MOCK-429 What were net sales?');
  check('mock: quota error in plain words with Try again', /rate limit|quota/i.test(t) && (await page.locator('[class*="st-key-retry-"]').count()) > 0, t.slice(0, 160).replace(/\n/g, ' '));
  t = await ask(page, 'MOCK-401 What were net sales?');
  check('mock: rejected key in plain words', /rejected the API key/.test(t), t.slice(0, 160).replace(/\n/g, ' '));
  check('mock: earlier answers stay on screen after errors', (await turns(page)) === 6);
  check('mock: no Streamlit exception or page error', (await exceptions(page)) === 0 && errors.length === 0, errors.join(' | ').slice(0, 200));
  await page.screenshot({ path: 'shots/mock_errors.png', fullPage: false });
  await browser.close();
}
fs.writeFileSync('results.json', JSON.stringify(results, null, 1));
console.log(`\n${results.filter(r => r.ok).length}/${results.length} passed · ${OUT}`);
process.exitCode = results.every(r => r.ok) ? 0 : 1;
})();
