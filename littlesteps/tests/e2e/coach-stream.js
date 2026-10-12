// Regression test: a streamed coach answer must stay on screen and in saved data after it finishes.
// Simulates claude.ai's `sample` capability with a slow, streaming fake reply (no db, so storage is local).
const { chromium } = require(process.env.PW || 'playwright');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 400, height: 860 } });
  const errs = [];
  p.on('pageerror', e => errs.push('PAGEERR ' + e.message));
  await p.addInitScript(() => {
    const ANSWER = '### What may be happening\nThis is a long streamed answer.\n- Point one\n- Point two\n\n### When to seek more support\nTalk to your paediatrician.';
    const sample = async (input, opts = {}) => {
      let text = '';
      for (const word of ANSWER.split(' ')) {             // ~2.5 s of streaming
        await new Promise(r => setTimeout(r, 150));
        text += (text ? ' ' : '') + word;
        opts.onText && opts.onText({ text, delta: word });
      }
      await new Promise(r => setTimeout(r, 400));        // finish after the last chunk
      return { text, truncated: false, modelTierApplied: 'default' };
    };
    sample.limits = async () => ({ maxPromptBytes: 262144 });
    sample.json = async () => [];
    window.claude = { use: async name => (name === 'sample' ? sample : null) };
  });
  await p.goto(process.env.URL || 'http://localhost:8000/_local.html');
  await p.click('text=Look around with a sample family');
  await p.waitForSelector('#tip-title');
  await p.click('.bottom-nav >> text=Coach');
  await p.fill('#coach-input', 'How do I handle tantrums?');
  await p.press('#coach-input', 'Enter');
  await p.waitForSelector('#stream-bubble >> text=Point one');
  await p.waitForSelector('#coach-input:not([disabled])', { timeout: 15000 });   // stream finished
  await p.waitForTimeout(3000);                                                  // "a few seconds later"
  const onScreen = await p.$$eval('.msg.assistant', els => els.map(e => e.textContent).join('\n'));
  if (!onScreen.includes('Talk to your paediatrician')) errs.push('answer not on screen after streaming finished');
  const saved = await p.evaluate(() => JSON.stringify(LS.store.data.coach.conversations));
  if (!saved.includes('Talk to your paediatrician')) errs.push('answer missing from saved conversation');
  await p.reload(); await p.waitForSelector('.child-chip');
  await p.click('.bottom-nav >> text=Coach');
  const afterReload = await p.$$eval('.msg.assistant', els => els.map(e => e.textContent).join('\n'));
  if (!afterReload.includes('Talk to your paediatrician')) errs.push('answer missing after reload');
  console.log(JSON.stringify({ errs }, null, 1));
  await b.close();
  process.exit(errs.length ? 1 : 0);
})();
