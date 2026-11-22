import assert from "node:assert/strict";
import { cp, mkdir, mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, relative, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [reportDir, screenshots, chrome] = process.argv.slice(2);
if (!reportDir || !screenshots || !chrome) {
  throw new Error("Usage: node scripts/check_rd_v3_report.mjs REPORT SCREENSHOTS CHROME");
}
const modulePath = process.env.PLAYWRIGHT_CORE;
const { chromium } = await import(modulePath ? pathToFileURL(resolve(modulePath)).href : "playwright-core");
const root = resolve(reportDir);
const temporary = await mkdtemp(join(tmpdir(), "v5-offline-rd-"));
const detached = join(temporary, "downloaded-report");
const gallery = JSON.parse(await readFile(join(root, "data/visualizations.json"), "utf8"));

async function localFile(path) {
  assert(path && !path.startsWith("..") && !path.includes("://"), path);
  const target = resolve(detached, path);
  assert(!relative(detached, target).startsWith(".."), path);
  assert((await stat(target)).isFile(), path);
}

await mkdir(screenshots, { recursive: true });
try {
  await cp(root, detached, { recursive: true });
  const images = Object.values(gallery).flatMap(states => Object.values(states).flatMap(entry => entry.plots));
  assert.equal(images.length, 240);
  await Promise.all([...new Set(images.map(p => p.src))].map(localFile));
  const browser = await chromium.launch({
    executablePath: chrome, headless: true,
    args: ["--disable-gpu", "--disable-dev-shm-usage"],
  });
  try {
    const page = await browser.newPage();
    const errors = [], network = [], viewports = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route(/^https?:/, route => {
      network.push(route.request().url());
      return route.abort();
    });
    const report = pathToFileURL(join(detached, "index.html")).href;
    for (const [width, height] of [[1440, 1050], [1024, 900], [768, 1024], [390, 844]]) {
      await page.setViewportSize({ width, height });
      await page.goto(report);
      await page.waitForFunction(() => [...document.images].every(i => !i.getAttribute("src") || (i.complete && i.naturalWidth > 0)));
      const docWidth = await page.evaluate(() => document.documentElement.scrollWidth);
      assert(docWidth <= width + 1, docWidth + " on " + width);
      viewports.push({ viewport: width, document: docWidth });
      await page.screenshot({ path: join(screenshots, "top-" + width + ".png") });
      if (width === 1440) {
        assert(await page.locator(".rd-results").evaluateAll(items => items.every(t => t.parentElement.scrollWidth <= t.parentElement.clientWidth + 1)));
        const sticky = await page.addStyleTag({ content: ".contents{position:static!important}" });
        for (const section of ["source", "protocol", "newstyle", "newcontent", "content_style", "conclusions"]) {
          await page.locator("#" + section).screenshot({ path: join(screenshots, section + "-desktop.png") });
        }
        await sticky.evaluate(el => el.remove());
      }
      if (width === 390) {
        await page.locator('#content_style .metric[data-run="J005"][data-state="final"][data-domain="new"]').click();
        await page.waitForFunction(() => document.querySelector("#visual-image").naturalWidth > 0);
        await page.screenshot({ path: join(screenshots, "popup-mobile.png") });
        await page.keyboard.press("Escape");
      }
    }

    await page.setViewportSize({ width: 1440, height: 1050 });
    const anchors = await page.locator("a[href], img[src], script[src], link[href]").evaluateAll(elements =>
      elements.map(el => el.getAttribute("href") ?? el.getAttribute("src")));
    const ids = await page.locator("[id]").evaluateAll(elements => elements.map(el => el.id));
    assert.equal(new Set(ids).size, ids.length);
    for (const anchor of anchors) {
      if (anchor.startsWith("#")) assert(ids.includes(anchor.slice(1)), anchor);
      else await localFile(anchor);
    }
    await page.locator(".metric-details > summary").evaluateAll(el => el.forEach(summary => summary.click()));
    const tested = new Set();
    const cases = await page.locator(".metric").evaluateAll(elements =>
      elements.map(e => [e.dataset.run, e.dataset.state, e.dataset.domain]));
    for (const [key, state, domain] of cases) {
      const id = [key, state, domain].join("/");
      if (tested.has(id)) continue;
      const metric = page.locator('.metric[data-run="' + key + '"][data-state="' + state + '"][data-domain="' + domain + '"]').first();
      await metric.click();
      assert(await page.locator("#visual-dialog").evaluate(d => d.open), id);
      const plots = gallery[key][state].plots;
      const expected = plots.find(p => p.id === domain + "-match");
      assert.equal(await page.locator("#visual-image").getAttribute("src"), expected.src, id);
      const recon = plots.find(p => p.id.endsWith("-recon"));
      await page.getByRole("tab", { name: recon.label, exact: true }).click();
      await page.waitForFunction(src => {
        const image = document.querySelector("#visual-image");
        return image.getAttribute("src") === src && image.complete && image.naturalWidth > 0;
      }, recon.src);
      if (id === "J005/final/new") await page.screenshot({ path: join(screenshots, "popup-desktop.png") });
      await page.keyboard.press("Escape");
      assert(!(await page.locator("#visual-dialog").evaluate(d => d.open)), id);
      tested.add(id);
    }
    const framework = page.locator(".model-trigger");
    await framework.hover();
    await page.locator("#model-preview").waitFor({ state: "visible" });
    await framework.click();
    assert.equal(await page.locator("#visual-image").getAttribute("src"), "assets/rd-v3-training.png");
    await page.keyboard.press("Escape");
    await page.locator("#run-J005 summary").click();
    assert(await page.locator("#run-J005").evaluate(d => d.open));
    assert.equal(await page.locator(".rd-results tbody tr").count(), 15);
    assert.deepEqual(errors, []);
    assert.deepEqual(network, []);
    const result = { status: "passed", detached_file_protocol: true, viewports, network, errors,
      local_links: anchors.length, gallery_images: images.length, checkpoint_links_tested: tested.size };
    await writeFile(join(root, "data/browser-validation.json"), JSON.stringify(result, null, 2) + "\n");
    console.log(JSON.stringify(result));
  } finally {
    await browser.close();
  }
} finally {
  await rm(temporary, { recursive: true, force: true });
}
