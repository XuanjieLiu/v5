"""Check a detached offline report, including browser layout, inside SLURM."""
import argparse
import json
import os
import shutil
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        for attribute in ("href", "src"):
            if attribute in attrs:
                self.links.append(attrs[attribute])
        if tag == "img" and attrs.get("id") != "visual-image":
            assert attrs.get("alt"), "Missing image description"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--screenshots", type=Path, required=True)
    args = parser.parse_args()
    assert os.environ.get("SLURM_JOB_ID"), "Use a SLURM allocation"
    root = args.report.resolve()
    from playwright.sync_api import sync_playwright
    # Raster export uses exactly the same SVG as the offline report.
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(executable_path="/usr/bin/google-chrome",headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        page=browser.new_page(viewport={"width":1400,"height":760},device_scale_factor=2)
        page.goto((root/"assets/model_full_finetuning.svg").as_uri(),wait_until="load")
        image=root/"assets/model_full_finetuning.png"
        page.screenshot(path=str(image))
        figures=Path(__file__).resolve().parents[1]/"research/figures"
        shutil.copy2(image,figures/"2026-10-25-finetuning-model-with-losses.png")
        browser.close()
    parsed = Assets()
    parsed.feed((root/"index.html").read_text())
    assert "Four numbered loss terms" in (root/"index.html").read_text()
    for asset in ("index.html", "assets/model_full_finetuning.svg", "assets/model_arithmetic.svg"):
        text=(root/asset).read_text().lower()
        assert not any(term in text for term in ("frozen operator", "frozen addition operator", "forzen")), f"Inconsistent frozen plus terminology: {asset}"
    for asset in ("index.html", "assets/model_full_finetuning.svg", "assets/loss_dictionary.svg"):
        assert "L5" not in (root/asset).read_text(), f"Outdated separate target-loss ID: {asset}"
    assert len(parsed.ids) == len(set(parsed.ids))
    for link in parsed.links:
        split = urlsplit(link)
        assert not split.scheme and not split.netloc, f"Nonportable link: {link}"
        if split.path:
            target = (root/unquote(split.path)).resolve()
            assert target.is_relative_to(root) and target.is_file(), f"Missing/escaping asset: {link}"
        if split.fragment:
            assert split.fragment in parsed.ids, f"Broken anchor: {link}"
    args.screenshots.mkdir(parents=True, exist_ok=True)
    galleries=json.loads((root/"data/visualizations.json").read_text())
    gallery_images=0
    for states in galleries.values():
        for gallery in states.values():
            assert len(gallery["plots"])==4
            for plot in gallery["plots"]:
                target=(root/plot["src"]).resolve()
                assert target.is_relative_to(root) and target.is_file()
                gallery_images+=1
    with tempfile.TemporaryDirectory(prefix="v5-offline-report-") as tmp:
        detached = Path(tmp)/"downloaded-report"
        shutil.copytree(root, detached)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"])
            checks, errors, remote = [], [], []
            page = browser.new_page()
            page.on("pageerror", lambda error: errors.append(str(error)))
            def offline(route):
                if route.request.url.startswith(("https:", "http:")):
                    remote.append(route.request.url)
                    route.abort()
                else:
                    route.continue_()
            page.route("**/*", offline)
            for width, height in ((1440,1050),(1024,900),(768,1024),(390,844)):
                page.set_viewport_size({"width":width,"height":height})
                page.goto((detached/"index.html").as_uri(),wait_until="load")
                page.evaluate("document.querySelectorAll('img').forEach(i => i.loading = 'eager')")
                page.wait_for_function("Array.from(document.images).every(i => !i.getAttribute('src') || (i.complete && i.naturalWidth > 0))")
                sizes = page.evaluate("({viewport:innerWidth, document:document.documentElement.scrollWidth, images:document.images.length})")
                assert sizes["document"] <= width + 1, sizes
                checks.append(sizes)
                page.screenshot(path=str(args.screenshots/f"top-{width}.png"))
                if width == 1440:
                    assert page.locator('#all-runs .table-scroll').evaluate('e => e.scrollWidth <= e.clientWidth + 1'), "Desktop summary table is clipped"
                    assert page.locator('#all-runs th, #all-runs td').evaluate_all('els => els.every(e => e.scrollWidth <= e.clientWidth + 1)'), "Summary cell text overflows"
                    style = page.add_style_tag(content=".contents{position:static!important}")
                    for name in ("framework","pages","same","budget","arithmetic","open-vq","all-runs","conclusions"):
                        page.locator(f"#{name}").screenshot(path=str(args.screenshots/f"{name}-desktop.png"))
                    style.evaluate("node => node.remove()")
                if width == 390:
                    page.locator("#arithmetic").scroll_into_view_if_needed()
                    page.screenshot(path=str(args.screenshots/"arithmetic-mobile.png"))
                    page.locator('#arithmetic .metric[data-run="R11"][data-state="best"][data-domain="ood"]').click()
                    page.wait_for_function("document.querySelector('#visual-image').naturalWidth > 0")
                    page.screenshot(path=str(args.screenshots/"popup-mobile.png"))
                    page.keyboard.press("Escape")
            # Exercise anchors, source disclosures, and the large local figures.
            page.set_viewport_size({"width":1440,"height":1050})
            page.goto((detached/"index.html").as_uri()+"#run-R10",wait_until="load")
            page.locator("#run-R10 summary").click()
            assert page.locator("#run-R10").get_attribute("open") is not None
            # Test every distinct recognition link against its exact saved figure.
            tested=set()
            selectors=page.locator('.metric').evaluate_all("els => els.map(e => ({run:e.dataset.run,state:e.dataset.state,domain:e.dataset.domain}))")
            for item in selectors:
                case=(item['run'],item['state'],item['domain'])
                if case in tested:
                    continue
                selector=f'.metric[data-run="{case[0]}"][data-state="{case[1]}"][data-domain="{case[2]}"]'
                page.locator(selector).first.click()
                assert page.locator('#visual-dialog').evaluate('d => d.open')
                gallery=galleries[case[0]][case[1]]
                expected=next(p['src'] for p in gallery['plots'] if p['id']==case[2]+'-match')
                assert page.locator('#visual-image').get_attribute('src')==expected
                page.wait_for_function("document.querySelector('#visual-image').complete && document.querySelector('#visual-image').naturalWidth > 0")
                page.get_by_role('tab',name='OOD reconstruction',exact=True).click()
                expected=next(p['src'] for p in gallery['plots'] if p['id']=='ood-recon')
                assert page.locator('#visual-image').get_attribute('src')==expected
                page.wait_for_function("document.querySelector('#visual-image').complete && document.querySelector('#visual-image').naturalWidth > 0")
                if case==('R11','best','ood'):
                    page.screenshot(path=str(args.screenshots/'popup-desktop.png'))
                page.keyboard.press('Escape')
                assert not page.locator('#visual-dialog').evaluate('d => d.open')
                tested.add(case)
            for section in ('pages','same','budget','arithmetic','open-vq'):
                button=page.locator(f'#{section} .model-trigger')
                button.hover()
                page.locator('#model-preview').wait_for(state='visible')
                if section=='same':
                    page.screenshot(path=str(args.screenshots/'hover-model.png'))
                button.click()
                page.get_by_role('tab',name='Loss formulas',exact=True).click()
                assert page.locator('#visual-image').get_attribute('src')=='assets/loss_dictionary.svg'
                page.keyboard.press('Escape')
            for selector in ('.result-table','.all-experiments'):
                for t in page.locator(selector).all():
                    assert t.locator('th.primary-metric').inner_text()=='Best OOD'
                    assert t.locator('th.num').first.evaluate("e => getComputedStyle(e).textAlign")=='right'
                    assert t.locator('td.num').first.evaluate("e => getComputedStyle(e).textAlign")=='right'
                    assert '85.065%' in t.locator('tbody tr').first.inner_text()
            for t in page.locator('.loss-switch').all():
                assert t.locator('thead th').count()==5
                assert t.locator('thead th').last.inner_text()=='L4 \u00b7 Arithmetic'
                for row in t.locator('tbody tr').all():
                    assert row.locator('td').count()==5
            assert page.locator('#all-runs tbody tr').count()==14
            assert page.locator('#all-runs .metric-high').count()==2
            assert page.locator('#all-runs .metric-low').count()==2
            assert not errors and not remote, {"errors":errors,"remote":remote}
            browser.close()
    result={"status":"passed","slurm_job":os.environ["SLURM_JOB_ID"],"detached_file_protocol":True,
            "network_requests":remote,"page_errors":errors,"viewports":checks,"local_links":len(parsed.links),
            "gallery_images":gallery_images,"checkpoint_links_tested":len(tested)}
    (args.screenshots/"validation.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
