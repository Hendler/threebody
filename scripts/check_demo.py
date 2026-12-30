"""Exercise the offline lab in a headless browser. Optionally record a WebP."""

import argparse
import csv
from itertools import combinations
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from build_demo import FILE, render


def load(page):
    # Playwright's offline WebKit driver blocks even a local file navigation.
    if page.context.browser.browser_type.name == "webkit":
        page.set_content(FILE.read_text(encoding="utf-8"))
    else:
        page.goto(FILE.as_uri())


def check(page):
    errors, network = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: network.append(r.url) if r.url.startswith("http") else None)
    page.set_default_timeout(5000)
    load(page)
    at = page.locator
    assert at("#error").is_hidden() and at("#play").get_attribute("title") == "Play simulation"
    assert at("#verdict").text_content() == "Signs resolved"
    assert at("#samples tr").count() == 4
    assert "0.567" in at("#bound").text_content()
    at("#play").click()
    page.wait_for_function("Number(document.querySelector('#seek').value) > .56")
    at("#play").click()
    at("#gotoPush").click()
    assert at("#angleL").text_content() == at("#angleR").text_content() == "60.00°"
    assert at("#pulse-label").is_visible()
    at("#togglePush").click()
    assert at("#download").is_disabled() and at("#duration").is_disabled()
    assert at("#samples tr").count() == 0
    at("#seek").press("End")
    assert at("#angleL").text_content() == at("#angleR").text_content() == "60.00°"
    at("#togglePush").click()
    assert at("#angleL").text_content() != at("#angleR").text_content()
    at("#rate").select_option("60")
    assert at("#verdict").text_content() == "Uncertain"
    at("#rate").select_option("240")
    assert at("#verdict").text_content() == "Signs resolved"
    at("[value=air]").check()
    at("#rate").select_option("0")
    at("#duration").select_option(".004")
    assert at("#verdict").text_content() == "Signs resolved"
    at("#duration").select_option(".020")
    assert at("#verdict").text_content() == "Uncertain"
    assert "1.573" in at("#bound").text_content()
    with page.expect_download() as saving:
        at("#download").click()
    with saving.value.path().open(newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8 and all(r["environment"] == "air" for r in rows)
    assert all(float(r["duration"]) == .02 for r in rows)
    assert float(rows[0]["time"]) < -.01 < float(rows[1]["time"]) < 0
    assert [float(r["initial_spin"]) for r in rows] == [1]*4+[-1]*4
    at("#duration").select_option("long")
    assert "1.169" in at("#bound").text_content()
    at("#compare").click()
    assert at("#duration").input_value() == ".003"
    assert "0.720" in at("#bound").text_content()
    before = at("#samples td:first-child").all_text_contents()
    readings = at("#samples td:nth-child(2)").all_text_contents()
    at("#compare").click()
    assert at("#duration").input_value() == "twin"
    assert before == at("#samples td:first-child").all_text_contents()
    assert readings != at("#samples td:nth-child(2)").all_text_contents()
    assert "0.720" in at("#bound").text_content()
    at("#hide").click()
    assert "Both read 90°" in at("#limitChart").text_content()
    at("#hide").click()
    assert "Both read 90°" not in at("#limitChart").text_content()
    at("#below").click()
    assert "sign is guaranteed" in at("#binaryNote").text_content()
    at("#above").click()
    assert "no rule" in at("#binaryNote").text_content()
    assert at("#above").get_attribute("aria-pressed") == "true"
    assert at("#frameButtons button").count() == 11
    assert at('#frameButtons button[aria-pressed="true"].beyond').count() == 0
    at("#frameButtons button").first.click()
    assert at('#frameButtons button[aria-pressed="true"]').count() == 5
    assert at('#frameButtons button[aria-pressed="true"].beyond').count() == 0
    prior = at("#clockNote").text_content()
    at("#sixFrames").click()
    assert at('#frameButtons button[aria-pressed="true"]').count() == 6
    assert at('#frameButtons button[aria-pressed="true"].beyond').count() > 0
    assert "Sign guaranteed" in at("#clockStatus").text_content()
    at("#sixFrames").click()
    assert at("#clockNote").text_content() == prior
    if page.context.browser.browser_type.name == "chromium":
        # Test the whole clock through the actual controls, including returning
        # from the six decisive frames to the previous five.
        page.evaluate("""groups => {
          const all = [...document.querySelectorAll("#frameButtons button")];
          const six = document.getElementById("sixFrames");
          const checked = b => b.getAttribute("aria-pressed")==="true";
          const outside = b => checked(b) && b.classList.contains("beyond");
          for (const group of groups) {
            all.forEach((b,i)=>{if (checked(b) && !group.includes(i)) b.click();});
            group.forEach(i=>{if(!checked(all[i])) all[i].click();});
            if(all.some(outside) || all.filter(checked).length!==5) throw Error("Bad five: "+group);
            six.click();
            if (!all.some(outside) || all.filter(checked).length!==6) throw Error("Bad six: "+group);
            six.click();
          }
        }""", list(combinations(range(11), 5)))
    at("#resetFrames").click()
    at("#playPair").click()
    page.wait_for_function("Number(document.querySelector('#seekPair').value) > -.44")
    at("#playPair").click()
    at("#gotoMid").click()
    assert at("#distanceB").text_content() == "1.003"
    at("#seekPair").press("End")
    assert float(at("#distanceB").text_content()) > 1.7
    assert float(at("#distanceBC").text_content()) > 2
    at("#kick").press("Home")
    page.wait_for_function("document.querySelector('#duration').disabled")
    at("#kick").press("End")
    page.wait_for_function("document.querySelector('#pushValue').textContent === '1.50'")
    at("#noise").select_option("100")
    at("#method summary").click()
    for width in (1360, 910, 810, 660, 390, 320):
        page.set_viewport_size({"width": width, "height": 860})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
        for key in ("#sky", "#orbits"):
            assert at(key).bounding_box()["height"] >= 195
    at("#reset").click()
    assert at("#duration").input_value() == "0"
    assert at("#noise").input_value() == "1" and at("#kick").input_value() == "1"
    assert at("#error").is_hidden(), at("#error").text_content()
    page.emulate_media(reduced_motion="no-preference")
    at("#replay").click()
    page.wait_for_function("Number(document.querySelector('#seek').value) > -1.24")
    page.emulate_media(reduced_motion="reduce")
    page.wait_for_function("document.querySelector('#play').title === 'Play simulation'")
    assert not errors and not network, (errors, network)


def record(page, target):
    # Stream directly to ffmpeg. Never write individual frames to disk.
    page.set_viewport_size({"width": 1250, "height": 880})
    page.goto("about:blank")
    load(page)
    stage = page.locator("#experiment .stage")
    stage.scroll_into_view_if_needed()
    bounds = stage.bounding_box()
    with TemporaryDirectory(dir=target.parent) as temp:
        result = Path(temp) / "spin.webp"
        cmd = ["ffmpeg", "-loglevel", "error", "-threads", "1", "-filter_threads", "1",
               "-f", "image2pipe", "-framerate", "12", "-i", "pipe:0", "-vf", "scale=760:-2",
               "-threads", "1", "-c:v", "libwebp_anim", "-quality", "78", "-loop", "0", str(result)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
            for i in range(81):
                page.locator("#seek").evaluate("""(input,t)=>{
                    input.value=t;
                    input.dispatchEvent(new Event('input'));
                }""", (i-40)/32)
                process.stdin.write(page.screenshot(clip=bounds, type="png"))
        if process.returncode:
            raise RuntimeError("ffmpeg failed")
        blob = result.read_bytes()
        if blob.count(b"ANMF") < 80 or len(blob) > 1_000_000:
            raise RuntimeError(f"Unexpected preview size or frame count ({len(blob)} bytes)")
        result.replace(target)
        print(f"{target}  {len(blob)} bytes")


def main():
    from playwright.sync_api import sync_playwright
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", choices=["chromium", "webkit", "firefox"], default="chromium")
    parser.add_argument("--preview", type=Path, help="Write the README animation to a .webp file")
    args = parser.parse_args()
    if args.preview and args.preview.suffix.lower() != ".webp":
        parser.error("choose a .webp file")
    if render().encode("utf-8") != FILE.read_bytes():
        parser.error("run just demo to rebuild the page")
    with sync_playwright() as playwright:
        flags = ["--disable-gpu", "--disable-background-networking"] if args.browser == "chromium" else []
        browser = getattr(playwright, args.browser).launch(headless=True, args=flags)
        page = browser.new_page(reduced_motion="reduce", offline=True, accept_downloads=True)
        check(page)
        print(args.browser, "offline interactions, CSV, playback, layout and reduced motion OK")
        if args.preview:
            record(page, args.preview)
        browser.close()


if __name__ == "__main__":
    main()
