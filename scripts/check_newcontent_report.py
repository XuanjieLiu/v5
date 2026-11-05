"""Validate the new-content report as a detached, network-free file:// package."""
import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlsplit

from check_offline_report import Assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--screenshots", required=True, type=Path)
    args = parser.parse_args()
    assert os.environ.get("SLURM_JOB_ID"), "Use SLURM, not the login node"
    from playwright.sync_api import sync_playwright
    root = args.report.resolve()
    args.screenshots.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True,
                                   args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"])
        page = browser.new_page(viewport={"width": 1400, "height": 760}, device_scale_factor=2)
        page.goto((root / "assets/model_full_finetuning.svg").as_uri(), wait_until="load")
        page.screenshot(path=str(root / "assets/model_full_finetuning.png"))
        shutil.copy2(root / "assets/model_full_finetuning.png", Path(__file__).resolve().parents[1] /
                     "research/figures/2026-11-02-newcontent-model_full_finetuning.png")
        browser.close()
    parsed = Assets(); parsed.feed((root / "index.html").read_text())
    assert len(parsed.ids) == len(set(parsed.ids))
    for link in parsed.links:
        parts = urlsplit(link)
        assert not parts.scheme and not parts.netloc
        if parts.path:
            target = (root / unquote(parts.path)).resolve()
            assert target.is_relative_to(root) and target.is_file(), link
        if parts.fragment:
            assert parts.fragment in parsed.ids, link
    galleries = json.loads((root / "data/visualizations.json").read_text())
    assert len(galleries) == 10
    for states in galleries.values():
        assert set(states) == {"baseline", "best", "final"}
        for gallery in states.values():
            assert len(gallery["plots"]) == 6
            for item in gallery["plots"]:
                path = (root / item["src"]).resolve()
                assert path.is_relative_to(root) and path.is_file()
    errors, remote, checks, tested = [], [], [], set()
    with tempfile.TemporaryDirectory(prefix="v5-content-report-") as tmp:
        detached = Path(tmp) / "downloaded-report"
        shutil.copytree(root, detached)
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True,
                                       args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"])
            page = browser.new_page()
            page.on("pageerror", lambda err: errors.append(str(err)))
            def offline(route):
                if route.request.url.startswith(("http:", "https:")):
                    remote.append(route.request.url); route.abort()
                else:
                    route.continue_()
            page.route("**/*", offline)
            for width, height in ((1440, 1050), (1024, 900), (768, 1024), (390, 844)):
                page.set_viewport_size(dict(width=width, height=height))
                page.goto((detached / "index.html").as_uri(), wait_until="load")
                page.evaluate("document.querySelectorAll('img').forEach(i => i.loading = 'eager')")
                page.wait_for_function("Array.from(document.images).every(i => !i.getAttribute('src') || (i.complete && i.naturalWidth>0))")
                size = page.evaluate("({width:innerWidth, scroll:document.documentElement.scrollWidth})")
                assert size["scroll"] <= width + 1, size
                checks.append(size)
                page.screenshot(path=str(args.screenshots / f"top-{width}.png"))
                if width == 1440:
                    assert page.locator('#all-runs .table-scroll').evaluate('e => e.scrollWidth <= e.clientWidth+1')
                    assert page.locator('.content-summary th, .content-summary td').evaluate_all('es => es.every(e => e.scrollWidth <= e.clientWidth+1)')
                    style = page.add_style_tag(content=".contents{position:static!important}")
                    for section in ("target", "framework", "protocol", "group1", "group2", "group3", "group4", "all-runs", "conclusions"):
                        page.locator(f"#{section}").screenshot(path=str(args.screenshots / f"{section}-desktop.png"))
                    style.evaluate("e => e.remove()")
                if width == 390:
                    page.locator('#group3 .metric[data-run="N07"][data-state="best"][data-domain="new"]').click()
                    page.wait_for_function("document.querySelector('#visual-image').complete && document.querySelector('#visual-image').naturalWidth>0")
                    page.screenshot(path=str(args.screenshots / "popup-mobile.png"))
                    page.keyboard.press("Escape")
            page.set_viewport_size(dict(width=1440, height=1050))
            cases = page.locator('.metric').evaluate_all("es => es.map(e => [e.dataset.run,e.dataset.state,e.dataset.domain])")
            for run, state, domain in cases:
                if (run, state, domain) in tested:
                    continue
                page.locator(f'.metric[data-run="{run}"][data-state="{state}"][data-domain="{domain}"]').first.click()
                assert page.locator('#visual-dialog').evaluate('d => d.open')
                expected = next(i['src'] for i in galleries[run][state]['plots'] if i['id'] == domain + '-match')
                assert page.locator('#visual-image').get_attribute('src') == expected
                page.get_by_role('tab', name='New reconstruction', exact=True).click()
                page.wait_for_function("document.querySelector('#visual-image').complete && document.querySelector('#visual-image').naturalWidth>0")
                if (run, state, domain) == ('N07', 'best', 'new'):
                    page.screenshot(path=str(args.screenshots / 'popup-desktop.png'))
                page.keyboard.press('Escape')
                assert not page.locator('#visual-dialog').evaluate('d => d.open')
                tested.add((run, state, domain))
            for group in range(1, 5):
                btn = page.locator(f'#group{group} .model-trigger')
                btn.hover(); page.locator('#model-preview').wait_for(state='visible')
                btn.click(); page.get_by_role('tab', name='Loss formulas', exact=True).click()
                assert page.locator('#visual-image').get_attribute('src') == 'assets/loss_dictionary.svg'
                page.keyboard.press('Escape')
            for t in page.locator('.result-table').all():
                assert t.locator('thead th').nth(1).inner_text() == 'Best new'
                assert t.locator('th.num').first.evaluate('e => getComputedStyle(e).textAlign') == 'right'
                assert 'Before fine-tuning' in t.locator('tbody tr').first.inner_text()
            assert page.locator('.content-summary tbody tr').count() == 10
            assert 'has not been run' in page.locator('#target').inner_text()
            assert not errors and not remote, dict(errors=errors, remote=remote)
            browser.close()
    result = dict(status="passed", slurm_job=os.environ["SLURM_JOB_ID"], detached_file_protocol=True,
                  viewports=checks, page_errors=errors, network_requests=remote,
                  local_links=len(parsed.links), gallery_images=180, checkpoint_links_tested=len(tested))
    (args.screenshots / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
