// Record the application for the demo video with Playwright (docs/demo_video.md).
//
//   node tools/demo_video/record.cjs offline|live [http://127.0.0.1:8501] [OUT_DIR]
//
// offline: the app started with VISUALDOC_LIVE=0. Shows only what offline mode really does: documents, the
//          pages keyword search would read, the viewer, and a scanned upload. No answer is generated or shown.
// live:    the app started with VISUALDOC_LIVE=1 after the rehearsal in docs/demo.md. Asks the five demo.md
//          questions (paid calls under the server's spend ceiling). Never point this at a mock server for footage.
// Writes OUT_DIR/app_<mode>.webm and OUT_DIR/beats_<mode>.json: each beat's start in seconds of the video, used by build.py to
// put the narration on the right footage.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const [mode = 'offline', url = 'http://127.0.0.1:8501', out = 'experiments/runs/demo_video'] = process.argv.slice(2);
if (!['offline', 'live'].includes(mode)) throw new Error(`mode must be offline or live, not ${mode}`);
const REPO = path.resolve(__dirname, '..', '..');
const SIZE = { width: 1600, height: 900 };

// Headless Chromium draws no pointer: show one so viewers can follow the clicks.
const CURSOR = `addEventListener('DOMContentLoaded', () => {
  const c = document.createElement('div');
  c.style.cssText = 'position:fixed;z-index:2147483647;pointer-events:none;width:18px;height:18px;margin:-9px 0 0 -9px;' +
    'border-radius:50%;background:rgba(29,78,216,.35);border:2px solid #1D4ED8;transition:transform .12s;left:-40px;top:-40px';
  document.body.appendChild(c);
  addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
  addEventListener('mousedown', () => { c.style.transform = 'scale(.7)'; }, true);
  addEventListener('mouseup', () => { c.style.transform = ''; }, true);
});`;

(async () => {
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch();
  // Load once without recording, so the video starts on a settled page.
  const warm = await browser.newPage({ viewport: SIZE });
  await warm.goto(url);
  await warm.waitForSelector('.st-key-chat_input textarea', { timeout: 120000 });
  await warm.close();

  const context = await browser.newContext({ viewport: SIZE, recordVideo: { dir: out, size: SIZE } });
  await context.addInitScript(CURSOR);
  const page = await context.newPage();
  const t0 = Date.now();
  const beats = [];
  const beat = id => { beats.push({ id, t: (Date.now() - t0) / 1000 }); console.log(`beat ${id} at ${beats.at(-1).t.toFixed(1)} s`); };
  const errors = [];
  page.on('pageerror', e => errors.push(String(e)));

  const visible = selector => page.locator(selector).filter({ visible: true }).first();
  const pause = ms => page.waitForTimeout(ms);
  async function idle() {
    await pause(700);
    await page.waitForFunction(() => !document.querySelector('[class*="st-key-stop-"]') &&
      !document.querySelector('[data-testid="stStatusWidget"]'), null, { timeout: 180000 });
    await pause(700);
  }
  async function click(locator) {
    const box = await locator.boundingBox();
    if (box) await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2, { steps: 18 });
    await pause(250);
    await locator.click();
  }
  async function ask(text) {
    const before = await page.locator('[class*="st-key-bot-"]').count();
    const input = visible('.st-key-chat_input textarea');
    await click(input);
    await input.pressSequentially(text, { delay: 28 });
    await pause(300);
    await page.keyboard.press('Enter');
    await page.waitForFunction(n => document.querySelectorAll('[class*="st-key-bot-"]').length > n, before,
      { timeout: 180000 });
    await idle();
    const turn = page.locator('[class*="st-key-bot-"]').last();
    await turn.scrollIntoViewIfNeeded();
    return turn;
  }
  async function openEvidence(turn) {
    const panel = turn.getByText('Evidence and how this answer was found');
    if (!(await panel.count())) return console.log('no Evidence panel on this turn (an error?): check the footage');
    await click(panel);
    await idle();
  }
  async function workflow(name) {
    await click(page.locator('.st-key-workflow').getByText(name));
    await idle();
  }
  async function citation(turn) {
    const chip = turn.locator('[class*="st-key-cite-"] button').first();
    if (await chip.count()) { await click(chip); await idle(); }
  }

  await page.goto(url);
  await page.waitForSelector('.st-key-chat_input textarea', { timeout: 120000 });
  await idle();
  // The live cut is labelled "Recorded live run": refuse an app that is not live (no key, or offline mode).
  const status = await page.locator('section[data-testid="stSidebar"]').innerText();
  if (mode === 'live' && !/Live · /.test(status)) throw new Error(`the app is not in live mode: ${status.slice(-160)}`);
  beat('open');
  await pause(1500);
  await click(visible('.st-key-doc-mattel_2024_q4_release button'));
  await idle();
  if (await page.locator('[class*="st-key-bot-"]').count()) {  // start from an empty conversation
    await click(visible('.st-key-new_chat button'));
    await idle();
  }

  if (mode === 'offline') {
    beat('q1');
    let turn = await ask("What were Mattel's net sales for the full year 2024?");
    await pause(2500);
    beat('viewer');
    await click(turn.getByRole('button', { name: /^p\. 5$/ }).first());
    await idle();
    await pause(4000);
    beat('upload');
    await page.locator('.st-key-upload input[type=file]').first().setInputFiles(path.join(REPO, 'resources/demo/harbor_demo.pdf'));
    await page.waitForSelector('[class*="st-key-doc-up-"]', { timeout: 300000 });
    await idle();
    turn = await ask('Which region has the longer bar in the distribution chart?');
    await click(turn.getByRole('button', { name: /^p\. 3/ }).first());
    await idle();
    await pause(3500);
    beat('end');
  } else {
    beat('q1');
    let turn = await ask("What were Mattel's fourth-quarter 2024 net sales?");
    await pause(1200);
    await citation(turn);
    await pause(3000);
    beat('q2');
    turn = await ask('How did that compare with the prior-year quarter?');
    await openEvidence(turn);
    await pause(3000);
    beat('q3');
    turn = await ask("What is Mattel's 2025 guidance for adjusted EPS?");
    await citation(turn);
    await pause(3000);
    beat('q4');
    await workflow('Deep analysis');
    turn = await ask('What share of full-year 2024 net sales came from North America?');
    await openEvidence(turn);
    await pause(4000);
    beat('q5');
    await workflow('Quick answer');
    turn = await ask("What was Mattel's share price at the end of 2024?");
    await pause(3500);
    beat('end');
  }

  const failures = await page.locator('[data-testid="stException"]').count();
  if (mode === 'live' && await page.getByText('Offline mode: no answer generated').count())
    throw new Error('an offline placeholder appeared in the live recording: do not use this footage');
  await page.screenshot({ path: path.join(out, `last_${mode}.png`) });
  const video = page.video();
  await context.close();
  fs.renameSync(await video.path(), path.join(out, `app_${mode}.webm`));
  fs.writeFileSync(path.join(out, `beats_${mode}.json`), JSON.stringify({ mode, url, recorded: new Date().toISOString(), beats }, null, 1));
  await browser.close();
  if (failures || errors.length) throw new Error(`the app showed ${failures} exception(s); page errors: ${errors.join(' | ')}`);
})();
