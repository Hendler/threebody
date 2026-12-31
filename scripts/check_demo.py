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


def orbit(page):
    at = page.locator
    scene, play, seek = at("#space"), at("#run3d"), at("#seek3d")
    assert at("#spin").is_hidden() and scene.is_visible()
    assert at("#orbitWarning").is_hidden()
    assert play.get_attribute("title") == "Play orbit"
    assert at("#scenario option").count() == 4
    assert float(at("#turnSpeed").text_content().split()[0]) > float(at("#turnFloor").text_content().split()[0])
    play.click()
    start = float(seek.input_value())
    page.wait_for_function("s=>Number(document.querySelector('#seek3d').value) > s+.04", arg=start)
    play.click()
    before = seek.input_value()
    lengths = at(".sideLegend").text_content()

    # On a paused orbit, view changes affect the pixels and leave the data alone.
    def pixels():
        page.evaluate("()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r(0))))")
        return scene.evaluate("e=>e.toDataURL()")

    frame = pixels()
    bounds = scene.bounding_box()
    x, y = (bounds[k]+bounds[d]/2 for k, d in [("x","width"), ("y","height")])
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x+75, y+55, steps=4)
    page.mouse.up()
    assert frame != pixels()
    assert at("#simulation .views [aria-pressed=true]").count() == 0
    for key in ("ArrowUp", "ArrowLeft", "+", "-"):
        frame = pixels()
        scene.press(key)
        assert frame != pixels()
    for key in ("above", "edge", "face", "home"):
        frame = pixels()
        button = at(f'[data-view="{key}"]')
        button.click()
        assert frame != pixels() and button.get_attribute("aria-pressed") == "true"
    for key in ("past", "plane", "triangle", "trails", "line", "labels"):
        frame = pixels()
        at("#"+key).click()
        assert frame != pixels(), key
        at("#"+key).click()
    for i in (0, 1, 2, -1):
        frame = pixels()
        at(f'[name="follow"][value="{i}"]').check()
        assert frame != pixels()
    assert seek.input_value() == before and at(".sideLegend").text_content() == lengths
    seek.press("End")
    assert 582 < float(at("#sweep").text_content()[:-1]) < 584
    for name in ("eight", "ring"):
        at("#scenario").select_option(name)
        assert at("#lineData").is_hidden()
    at("#scenario").select_option("pass")
    seek.press("Home")
    assert "line up" in at("#lineStory").text_content()
    assert "0.93" in at("#turnSpeed").text_content()
    at("#restore3d").click()
    page.evaluate("location.hash = 'weigh'")
    first = at("#estimates tr").first
    first.wait_for()
    assert first.locator("td").all_text_contents() == ["1", "0.999981", "0.999983"]
    at("#accelerating").check()
    assert first.locator("td").all_text_contents() == ["1", "0.999981", "1.185905"]
    at("#weighSwap").click()
    assert at("#scenario").input_value() == "ring"
    assert "total near 3.0000" in at("#weighStory").text_content()
    at("#accelerating").uncheck()
    assert first.locator("td").all_text_contents() == ["1", "—", "0.999987"]
    at("#weighSwap").click()
    assert at("#scenario").input_value() == "tilt"
    assert at("#twoError").text_content() == "19,815 km"
    assert at("#threeError").text_content() == "0.90 km"
    at("#moonView").click()
    assert at("#moonView").get_attribute("aria-pressed") == "true"
    at("#lunarSeek").press("Home")
    assert at("#threeError").text_content() == "0 km"
    at("#lunarSeek").press("ArrowRight")
    assert at("#threeError").text_content() == "0.004 km"
    at("#lunarPlay").click()
    page.wait_for_function("Number(document.querySelector('#lunarSeek').value)>=2")
    at("#lunarPlay").click()
    at("#lunarSeek").press("End")
    assert at("#threeError").text_content() == "0.90 km"
    at("#earthView").click()
    at(".orbitCaption a").click()
    at("#inputs3d").wait_for(state="visible")
    at("#body0-0").fill("1.01")
    at("#inputs3d [type=submit]").click()
    assert at("#orbitName").text_content() == "Custom"
    assert at("#weighName").text_content() == "Custom orbit"
    assert abs(float(first.locator("td").nth(1).text_content())-1.01) < .0001
    play.click()
    with page.expect_download() as save:
        at("#trackCsv").click()
    with save.value.path().open(newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 541 and float(rows[0]["A_mass"]) == 1.01
    assert abs(float(rows[0]["A_x"])+1) < 1e-12
    assert all(float(row["line_rate"]) > float(row["lower_bound"]) for row in rows)
    assert all(float(a["sweep_rad"]) < float(b["sweep_rad"]) for a, b in zip(rows, rows[1:]))
    for j in (1, 2, 3):
        at(f"#body0-{j}").fill(at(f"#body1-{j}").input_value())
    at("#inputs3d [type=submit]").click()
    assert "last valid orbit" in at("#formNote").text_content()
    at("#undo3d").click()
    assert at("#body0-0").input_value() == "1"
    at("#above3d").click()
    assert at('[data-view=above]').get_attribute("aria-pressed") == "true"
    at("#pass3d").click()
    assert at("#scenario").input_value() == "pass"
    at("#restore3d").click()
    for w in (1360, 910, 810, 660, 440, 390, 320):
        page.set_viewport_size({"width":w,"height":900})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), w
        assert scene.bounding_box()["height"] >= 300
    page.set_viewport_size({"width":1360,"height":900})
    at("#otherLab").click()
    at("#spin").wait_for(state="visible")


def check(page):
    errors, network = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: network.append(r.url) if r.url.startswith("http") else None)
    page.set_default_timeout(5000)
    load(page)
    orbit(page)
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
    at(".back3d").click()
    at("#space").wait_for(state="visible")
    assert at("#spin").is_hidden()
    assert not errors and not network, (errors, network)


def record(page, target, *, motion=False):
    # Stream directly to ffmpeg. Never write individual frames to disk.
    page.set_viewport_size({"width": 1250, "height": 880})
    page.goto("about:blank")
    load(page)
    if motion:
        stage = page.locator("#simulation .stage")
        control = page.locator("#seek3d")
    else:
        page.locator("#otherLab").click()
        stage = page.locator("#experiment .stage")
        control = page.locator("#seek")
    stage.scroll_into_view_if_needed()
    bounds = stage.bounding_box()
    with TemporaryDirectory(dir=target.parent) as temp:
        result = Path(temp) / "spin.webp"
        cmd = ["ffmpeg", "-loglevel", "error", "-threads", "1", "-filter_threads", "1",
               "-f", "image2pipe", "-framerate", "12", "-i", "pipe:0", "-vf", "scale=760:-2",
               "-threads", "1", "-c:v", "libwebp_anim", "-quality", "60" if motion else "78", "-loop", "0", str(result)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
            for i in range(81):
                control.evaluate("""(input,t)=>{
                    input.value=t;
                    input.dispatchEvent(new Event('input'));
                }""", .55+i*.06 if motion else (i-40)/32)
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
    parser.add_argument("--orbit-preview", type=Path, help="Record the moving 3D triangle")
    args = parser.parse_args()
    if any(p and p.suffix.lower() != ".webp" for p in [args.preview, args.orbit_preview]):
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
        if args.orbit_preview:
            record(page, args.orbit_preview, motion=True)
        browser.close()


if __name__ == "__main__":
    main()
