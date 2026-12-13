// Offline UI regression. Run with Node and Playwright, optionally set CHROME_BIN.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');

const answer = [
  '根据本书第11章的论述，智能体设计主要涵盖以下几个维度：',
  '', '---', '', '### 一、智能体的核心定义与演进脉络', '',
  '1. **定义**：智能体是具有环境感知、决策制定及动作执行能力的自主算法系统 [S5]。',
  '2. **演进历程**：',
  '   * **基于规则的早期智能体**：依赖预先定义的规则 [S2]。',
  '   * **基于模型的智能体**：利用机器学习构建决策模型。',
  '   * **基于大语言模型的智能体**：使用语言模型作为核心组件。',
  '', '### 二、示例', '', '| 项目 | 表达式 |', '| --- | --- |',
  '| 概率 | $P(a_t | s_t)$ |', '', '$$V(s) = \\sum_{a} P(a|s) Q(s,a)$$',
  '', '行内公式 \\(x_i^2\\)，代码 `$x$ [S5]`。',
  '', '```txt', '• $x$ [S2] <b>', '```', '', '<b>示例</b>',
].join('\n');

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME_BIN });
  try {
    const page = await browser.newPage({ viewport: { width: 1600, height: 1280 } });
    page.setDefaultTimeout(5000);
    const errors = [];
    page.on('pageerror', e => { errors.push(e.message); console.error(e); });
    await page.routeWebSocket(/.*/, () => {});
    await page.route('**/*', route => {
      const url = new URL(route.request().url());
      if (url.hostname !== 'reader.test') return route.abort();
      const file = url.pathname;
      if (file === '/api/documents') return route.fulfill({ json: { documents: [{ filename: 'demo.txt', type: 'txt', size_bytes: 100 }] } });
      if (file === '/api/reader/meta') return route.fulfill({ json: { mode: 'text', sections: [] } });
      if (file === '/api/reader/ask') return route.fulfill({ json: { status: 'success', data: {
        answer, sources: [{ id: 'S5', snippet: '定义' }, { id: 'S2', snippet: '规则' }],
      } } });
      if (file.startsWith('/api/')) return route.fulfill({ json: {} });
      const local = path.join(__dirname, '..', 'static', file === '/' ? 'index.html' : file);
      return fs.existsSync(local) && fs.statSync(local).isFile() ? route.fulfill({ path: local }) : route.abort();
    });
    await page.goto('http://reader.test/');
    for (const fresh of [true, false]) {
      if (!fresh) await page.reload();
      await page.locator('#tab-nav-reader').click();
      await page.locator('.reader-doc-item.active').waitFor();
      if (fresh) {
        await page.locator('#reader-ai-input').fill('这本书涉及哪些智能体设计？');
        await page.locator('#btn-reader-ai-send').click();
      }
      const md = page.locator('.reader-msg.assistant .reader-md');
      await page.locator('.reader-msg.assistant .reader-sources-details').waitFor({ state: 'attached' });
      if (process.argv[2]) await md.screenshot({ path: path.join(process.argv[2], fresh ? 'new.png' : 'history.png') });
      assert.equal(await md.locator('hr').count(), 1);
      assert.equal(await md.locator('h3').count(), 2);
      assert.equal(await md.locator('ol > li > ul > li').count(), 3);
      assert.equal(await md.locator('strong').count(), 5);
      assert.equal(await md.locator('em, b, .katex-error').count(), 0);
      assert.equal(await md.locator('tbody td').count(), 2);
      assert.equal(await md.locator('.katex').count(), 3);
      assert.equal(await md.locator('.reader-math-display .katex').count(), 1);
      assert.equal(await md.locator('pre code').textContent(), '• $x$ [S2] <b>');
      assert.equal(await md.locator('.inline-code').textContent(), '$x$ [S5]');
      assert.equal(await md.locator('.reader-cite-badge').count(), 2);
      await md.locator('[data-sid="S2"]').click();
      await page.locator('details[open] .reader-source-card.highlight[data-sid="S2"]').waitFor();
      const saved = await page.evaluate(() => JSON.parse(localStorage.getItem('tiangong_reader_chat_v1::demo.txt')));
      assert.equal(saved[1].content, answer);
      assert.deepEqual(errors, []);
      console.log(fresh ? 'New answer passed' : 'History passed');
    }
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
