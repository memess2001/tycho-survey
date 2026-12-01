// Step through a page built by relay_video_build.py and save one PNG per frame.
// Usage: node relay_video_capture.js PAGE.html FRAME_DIR [fps] [only_time]
// Frames whose picture does not change are written as links to the previous file. With only_time, one frame is saved.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

(async () => {
  const [page_path, dir, fpsArg, only] = process.argv.slice(2);
  const fps = parseInt(fpsArg || '8', 10);
  fs.mkdirSync(dir, { recursive: true });
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
  await page.goto('file://' + path.resolve(page_path));
  await page.evaluate(() => document.fonts.ready);
  if (only !== undefined) {
    await page.evaluate(t => window.setTime(t), parseFloat(only));
    await page.screenshot({ path: path.join(dir, `still_${only}.png`) });
    await browser.close();
    return;
  }
  const total = await page.evaluate(() => window.TOTAL);
  const n = Math.round(total * fps);
  let last = null, lastFile = null, shots = 0;
  for (let i = 0; i < n; i++) {
    const sig = await page.evaluate(t => window.setTime(t), i / fps);
    const file = path.join(dir, String(i).padStart(5, '0') + '.png');
    if (sig === last) fs.linkSync(lastFile, file);
    else { await page.screenshot({ path: file }); shots++; last = sig; lastFile = file; }
  }
  console.log(`frames ${n}, screenshots ${shots}, seconds ${total}`);
  await browser.close();
})();
