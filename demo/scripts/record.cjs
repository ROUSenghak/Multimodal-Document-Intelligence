// Record the demonstration from the running application (demo/README.md).
//
//   node demo/scripts/record.cjs [http://127.0.0.1:8501] [OUT_DIR]
//
// The app must run in live mode. Answers are real: the script refuses an offline app and an offline placeholder.
// Frames come from Chromium's own screencast at twice the CSS size, so close-ups stay sharp. Writes OUT_DIR/frames/
// (JPEG), frames.json (time of each frame), events.json (what happened when, and what the app answered) and three
// screenshots of the same conversation. OUT_DIR is git-ignored; build.py copies the screenshots to docs/assets/images/.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const [url = 'http://127.0.0.1:8501', out = 'demo/output/recording'] = process.argv.slice(2);
const SIZE = { width: 1440, height: 750 };  // the app area of a 1920x1080 frame, above the subtitle band
const SCALE = 2;

// Headless Chromium draws no pointer: draw an ordinary arrow, with a ring on click.
const CURSOR = `addEventListener('DOMContentLoaded', () => {
  const c = document.createElement('div');
  c.id = 'pointer';
  c.style.cssText = 'position:fixed;z-index:2147483647;pointer-events:none;left:-60px;top:-60px;width:26px;height:26px';
  c.innerHTML = '<div style="position:absolute;left:-13px;top:-13px;width:30px;height:30px;border-radius:50%;background:rgba(29,78,216,.28);transform:scale(0);transition:transform .18s"></div>' +
    '<svg width="26" height="26" viewBox="0 0 24 24" style="position:absolute;filter:drop-shadow(0 1px 1.5px rgba(0,0,0,.35))"><path d="M3 2l14 11.2-6.3.8 3.7 7.3-2.7 1.4-3.7-7.4L3.6 20z" fill="#0F172A" stroke="#fff" stroke-width="1.4"/></svg>';
  document.body.appendChild(c);
  const ring = c.firstChild;
  addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
  addEventListener('mousedown', () => { ring.style.transform = 'scale(1)'; setTimeout(() => ring.style.transform = 'scale(0)', 260); }, true);
});`;

(async () => {
  fs.rmSync(out, { recursive: true, force: true });
  fs.mkdirSync(path.join(out, 'frames'), { recursive: true });
  // The device-scale flag, not Playwright's emulation: emulated pages are screencast at 1x.
  const browser = await chromium.launch({ args: [`--force-device-scale-factor=${SCALE}`,
    `--window-size=${SIZE.width},${SIZE.height}`, '--hide-scrollbars'] });
  const context = await browser.newContext({ viewport: null });
  await context.addInitScript(CURSOR);
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', e => errors.push(String(e)));

  const visible = selector => page.locator(selector).filter({ visible: true }).first();
  const pause = ms => page.waitForTimeout(ms);
  const lastTurn = () => page.locator('[class*="st-key-bot-"]').last();
  const settled = () => page.waitForFunction(() => !document.querySelector('[class*="st-key-stop-"]') &&
    !document.querySelector('[data-testid="stStatusWidget"]'), null, { timeout: 180000 });
  const idle = async () => { await pause(600); await settled(); await pause(400); };

  await page.goto(url);
  await page.waitForSelector('.st-key-chat_input textarea', { timeout: 120000 });
  await idle();
  const sidebar = await page.locator('section[data-testid="stSidebar"]').innerText();
  if (!/Connected/.test(sidebar)) throw new Error('the app is not in live mode');
  // Open on a table, so that the first citation visibly moves the viewer.
  await visible('.st-key-view_page input').fill('12');
  await page.keyboard.press('Enter');
  await idle();
  await page.evaluate(() => document.activeElement.blur());

  // --- capture
  const cdp = await context.newCDPSession(page);
  const frames = [], events = [];
  let pending = Promise.resolve();
  cdp.on('Page.screencastFrame', ({ data, metadata, sessionId }) => {
    const name = `${String(frames.length).padStart(6, '0')}.jpg`;
    frames.push({ name, t: metadata.timestamp });
    pending = pending.then(() => fs.promises.writeFile(path.join(out, 'frames', name), Buffer.from(data, 'base64')));
    cdp.send('Page.screencastFrameAck', { sessionId }).catch(() => {});
  });
  await cdp.send('Page.startScreencast', { format: 'jpeg', quality: 92,
    maxWidth: SIZE.width * SCALE, maxHeight: SIZE.height * SCALE, everyNthFrame: 1 });
  async function event(id) {
    const turn = lastTurn();
    events.push({ id, t: Date.now() / 1000, text: (await turn.count()) ? await turn.innerText() : null });
    console.log(id);
  }

  let at = [720, 420];
  async function moveTo(x, y, ms = 650) {  // eased, so the pointer glides instead of jumping
    const steps = Math.round(ms / 16), [x0, y0] = at;
    for (let i = 1; i <= steps; i++) {
      const p = i / steps, e = p < .5 ? 4 * p ** 3 : 1 - (-2 * p + 2) ** 3 / 2;
      await page.mouse.move(x0 + (x - x0) * e, y0 + (y - y0) * e);
      await pause(12);
    }
    at = [x, y];
  }
  async function click(locator, ms) {
    await locator.scrollIntoViewIfNeeded();
    const b = await locator.boundingBox();
    await moveTo(b.x + Math.min(b.width / 2, 120), b.y + b.height / 2, ms);
    await pause(180);
    await page.mouse.down(); await pause(70); await page.mouse.up();
  }
  async function ask(id, text) {
    const before = await page.locator('[class*="st-key-bot-"]').count();
    const input = visible('.st-key-chat_input textarea');
    await click(input);
    await event(`${id}.type`);
    await input.pressSequentially(text, { delay: 24 });
    await pause(250);
    await event(`${id}.sent`);
    await page.keyboard.press('Enter');
    await page.waitForFunction(n => document.querySelectorAll('[class*="st-key-bot-"]').length > n, before, { timeout: 180000 });
    await settled();
    await pause(900);
    await event(`${id}.answer`);
  }
  const sources = () => lastTurn().locator('[class*="st-key-cite-"] button');

  await moveTo(720, 420, 100);
  await event('open');
  await pause(1200);
  await click(visible('.st-key-view_next button'), 900);
  await pause(1600);
  await event('collapse');
  await click(page.locator('[data-testid="stSidebarCollapseButton"] button'), 900);
  await pause(1400);

  await ask('q1', "What were Mattel's fourth-quarter 2024 net sales?");
  await pause(1600);
  await event('q1.cite');
  await click(sources().first());
  await pause(3500);

  await ask('q2', 'How did that compare with the prior-year quarter?');
  await pause(3000);

  await ask('q3', "What is Mattel's 2025 guidance for adjusted EPS?");
  await pause(4500);

  await event('q4.mode');
  await click(page.locator('.st-key-workflow').getByText('Deep analysis'));
  await idle();
  await ask('q4', 'What share of full-year 2024 net sales came from North America?');
  await pause(3500);
  // The agent may take the total from another page on another day: follow the sources it gives.
  await event('q4.cite');
  await click(sources().last());
  await pause(3000);
  await event('q4.cite2');
  await click(sources().first());
  await pause(3000);
  await event('q4.evidence');
  await click(lastTurn().getByText('View calculation and evidence'));
  await idle();
  await page.locator('.st-key-chat_pane').evaluate(pane => pane.scrollBy({ top: 330, behavior: 'smooth' }));
  await pause(3000);
  await event('q4.end');
  await click(lastTurn().getByText('View calculation and evidence'));
  await idle();

  await click(page.locator('.st-key-workflow').getByText('Quick answer'));
  await idle();
  await ask('q5', "What was Mattel's share price at the end of 2024?");
  await pause(4000);
  await event('end');

  await cdp.send('Page.stopScreencast');
  await pending;
  fs.writeFileSync(path.join(out, 'frames.json'), JSON.stringify(frames));
  fs.writeFileSync(path.join(out, 'events.json'), JSON.stringify({ size: SIZE, scale: SCALE, events }, null, 1));

  // --- screenshots of the same conversation, for the README
  async function shoot(name, index) {
    const turn = page.locator('[class*="st-key-bot-"]').nth(index);
    const question = page.locator('[class*="st-key-user-"]').nth(index);
    await turn.locator('[class*="st-key-cite-"] button').first().click();
    await idle();
    await question.evaluate(node => { const pane = node.closest('.st-key-chat_pane');
      pane.scrollTop += node.getBoundingClientRect().top - pane.getBoundingClientRect().top - 12; });
    await page.mouse.move(2, 2);  // no hover effect, and no drawn pointer
    await page.evaluate(() => { document.getElementById('pointer').style.display = 'none'; });
    await page.evaluate(() => document.activeElement.blur());
    await pause(1200);
    await page.screenshot({ path: path.join(out, `${name}.png`) });
  }
  await shoot('visualdoc_citations', 2);
  await shoot('visualdoc_deep_analysis', 3);
  await page.locator('[data-testid="stExpandSidebarButton"]').click();
  await idle();
  await shoot('visualdoc_interface', 3);
  const failures = await page.locator('[data-testid="stException"]').count();
  const offline = await page.getByText('Offline mode: no answer generated').count();
  await browser.close();
  console.log(`${frames.length} frames`);
  if (offline) throw new Error('an offline placeholder appeared: do not use this footage');
  if (failures || errors.length) throw new Error(`the app showed ${failures} exception(s); page errors: ${errors.join(' | ')}`);
})();
