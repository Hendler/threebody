"""Exercise the offline lab in a headless browser. Optionally record a WebP."""

import argparse
import csv
from itertools import combinations
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from build_demo import FILE, render
from triangle_wave import OMEGA


def load(page):
    # Playwright's offline WebKit driver blocks even a local file navigation.
    if page.context.browser.browser_type.name == "webkit":
        page.set_content(FILE.read_text(encoding="utf-8"))
    else:
        page.goto(FILE.as_uri())


def curve(page):
    at = page.locator
    scene, seek = at("#curveSpace"), at("#curveSeek")
    assert at("#curveTitle").is_visible() and scene.is_visible()
    def check_proof():
        proof = at("#curveProof")
        assert proof.is_visible() and "bob once per turn" in at("#curveFinding").inner_text()
        assert proof.bounding_box()["y"] + proof.bounding_box()["height"] <= scene.bounding_box()["y"]
        formulas = proof.locator("math[display=block]")
        assert formulas.count() == 3
        for formula in formulas.all():
            assert formula.is_visible() and formula.get_attribute("aria-label")
            assert formula.evaluate("el => el.getBoundingClientRect().right <= innerWidth")
    check_proof()
    assert at("#ideaLink").get_attribute("href") == "#curveProof"
    initial = ["0.291 mm", "38.1 cm", "0.8 mm", "101 m", "44.9 km"]
    assert at(".curveTable td").all_text_contents() == initial
    assert at("#curveVerdict").text_content().startswith("Sixth-order Hermite missed")
    assert "63 corrections and 64 pairs" in at("#curveWork").text_content()
    assert at("#curvePlay").get_attribute("aria-label") == "Play orbit"
    at("#curveZero").click()
    assert seek.get_attribute("aria-valuetext") == "Step 0 of 64"
    at("#curvePlay").click()
    page.wait_for_function("document.querySelector('#curveSeek').valueAsNumber > .04")
    at("#curvePlay").click()
    seek.press("End")
    assert at("#curveTime").text_content() == "64 / 64"

    def pixels():
        return scene.evaluate("e=>e.toDataURL()")

    scene.scroll_into_view_if_needed()
    frame = pixels()
    box = scene.bounding_box()
    x, y = box["x"]+box["width"]/2, box["y"]+box["height"]/2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x+70, y+40, steps=4)
    page.mouse.up()
    assert pixels() != frame
    for action in (lambda: scene.press("ArrowLeft"), at("#curveSides").uncheck, at("#curvePlane").check):
        frame = pixels()
        action()
        assert pixels() != frame
    assert at(".curveTable td").all_text_contents() == initial
    assert at("#curveTime").text_content() == "64 / 64"
    with page.expect_download() as save:
        at("#curveCsv").click()
    with save.value.path().open(newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["step"]) for r in rows] == list(range(65))
    assert float(rows[0]["BC_x_m"]) == 1_000_000
    assert abs(float(rows[16]["CA_z_m"])-1000) < 1

    at("#curveRate").check()
    assert at("#curveSpin").text_content() == "35.6 cm"
    assert at("#curveFitted").text_content() == "0.8 mm"
    at("#curveRate").uncheck()
    at("#curveNudge").select_option("0.002")
    assert at("#curveSpin").text_content() == "1.16 mm"
    assert at("#curveFitted").text_content() == "3.2 mm"
    at("#curveSteps").select_option("32")
    assert at("#curveFitted").text_content() == "4.88 cm"
    assert "30 corrections" in at("#curveWork").text_content()
    at("#curveSteps").select_option("64")
    at("#curveNudge").select_option("0.1")
    assert at(".curveTable td").all_text_contents()[:2] == ["2.64 m", "26.2 cm"]
    assert at("#curveVerdict").text_content().startswith("Sixth-order Hermite is closest")

    at("#curveMoon").check()
    assert at("#curveNudge").is_hidden() and at("#curveOrbit").is_visible()
    assert at("#curveFitted").text_content() == "1.05 mm"
    assert at("#curveSpin").text_content() == "0.262 mm"
    assert at("#curveRate").is_hidden()
    assert at("#curveKepler").text_content() == "0.349 μm"
    frame = pixels()
    at("#curveZoom").uncheck()
    assert pixels() != frame and "True distances" in at("#curveScale").text_content()
    assert at("#curveFitted").text_content() == "1.05 mm"
    at("#curveOrbit").select_option("0.001")
    assert at(".curveTable td").all_text_contents()[:2] == ["25.6 cm", "36.5 cm"]
    size = page.viewport_size
    page.set_viewport_size({"width":320, "height":720})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert scene.bounding_box()["height"] >= 280
    assert at("#curveLegend").is_visible()
    check_proof()
    page.set_viewport_size(size)
    at("#curveReset").click()
    assert at("#curveTriple").is_checked() and at("#curveZoom").is_checked()
    assert at("#curveSides").is_checked() and not at("#curvePlane").is_checked()
    assert at(".curveTable td").all_text_contents() == initial
    page.evaluate("scrollTo(0,0)")


def detector(page):
    at = page.locator
    canvas = at("#detectorSpace")
    at(".detectorJump").click()
    assert canvas.is_visible() and at("#detectorTruth").is_hidden()
    assert at("#detectorPosition").text_content() == "0.75, -0.25, 1.6"
    assert at("#detectorMass").text_content() == "0.4"
    assert "Three planes" in at("#detectorStatus").text_content()
    assert at("#detector a[href='docs/detector.pdf']").is_visible()
    citation = at("#detector .waveHeading .detectorSource")
    assert citation.is_visible() and "OpenAI" in citation.inner_text()
    source = ("https://github.com/openai/math/blob/main/preprints/"
              "Tidal-observation-and-steering-in-the-Newtonian-N-body-problem-December-29-2026/")
    assert citation.get_by_role("link", name="Tidal observation and steering in the Newtonian N-body problem").get_attribute("href") == source + "paper.pdf"
    assert citation.get_by_role("link", name="Theorem 2.1").get_attribute("href") == source + "build/main.tex#L370-L421"
    def pixels():
        return canvas.evaluate("el=>el.toDataURL()")
    for action in (lambda: canvas.press("ArrowRight"), at("#detectorPlanes").uncheck,
                   at("#detectorReveal").check):
        previous = pixels()
        action()
        assert previous != pixels()
    assert at("#detectorTruth").is_visible()
    at("#detectorPlanes").check()
    at("#detectorNoise").select_option("1e-5")
    def checked_error():
        error = float(at("#detectorError").text_content())
        assert 0 < error <= float(at("#detectorBound").text_content().removeprefix("≤ "))
        return error
    far = checked_error()
    mode = at("#detectorMode")
    mode.select_option("near")
    assert checked_error() > 25*far
    mode.select_option("axis")
    assert at("#detectorPulse").is_disabled()
    at("#detectorNoise").select_option("0")
    assert at("#detectorStatus").text_content() == "Height unknown"
    assert at("#detectorPosition").text_content() == "Unavailable"
    at("#detectorPulse").check()
    assert at("#detectorPosition").text_content() == "0, 0, 1.6"
    assert at("#detectorMass").text_content() == "0.4"
    assert at("#detectorNoise").is_disabled()
    mode.select_option("tie")
    assert not at("#detectorPulse").is_checked()
    assert at("#detectorPosition").text_content() == "0, 0.6, 1.6"
    mode.select_option("none")
    assert at("#detectorStatus").text_content() == "No signal resolved"
    assert at("#detectorPosition").text_content() == "Unavailable"
    size = page.viewport_size
    page.set_viewport_size({"width":320, "height":720})
    mode.select_option("offset")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert canvas.bounding_box()["height"] >= 280
    page.set_viewport_size(size)
    at("#detectorReset").click()
    assert at("#detectorTruth").is_hidden() and at("#detectorPlanes").is_checked()
    page.evaluate("scrollTo(0,0)")


def findings(page):
    at = page.locator
    result = at(".finding")
    assert result.is_visible() and at("#curve").bounding_box()["y"] < 160
    assert at("#curve").bounding_box()["y"] < result.bounding_box()["y"]
    assert "Predict the first lineup" in at("#finding").text_content()
    assert "B is at least as heavy as A" in result.locator("strong").text_content()
    assert "If A is heavier" in result.text_content()
    assert result.locator("a[href$='/docs/side-order.md']").is_visible()
    assert result.locator("a[href$='/docs/three-body-history.md']").is_visible()
    assert at(".evidence a[href$='/docs/lineup-certificate.md']").is_visible()
    assert "90.92%" in at(".evidence").text_content()
    assert at("#lineup").bounding_box()["y"] < at("#simulation").bounding_box()["y"]
    at(".findingLinks a[href='#simulation']").click()
    assert page.url.endswith("#simulation")


def lineup(page):
    at = page.locator
    at(".tryLinks a[href='#lineup']").click()
    assert page.url.endswith("#lineup")
    assert "B is heaviest" in at("#dropRule").text_content()
    canvas = at("#dropSpace")
    original = canvas.evaluate("e=>e.toDataURL()")
    canvas.press("ArrowRight")
    assert original != canvas.evaluate("e=>e.toDataURL()")
    at("#dropPlane").uncheck()
    at("#dropSides").uncheck()
    at("#dropHeavyA").check()
    assert at("#dropResult").text_content() == "B between A and C"
    at("#dropPlay").click()
    page.wait_for_function("Number(document.querySelector('#dropSeek').value) > .01")
    at("#dropEnd").click()
    assert at("#dropNow").text_content() == "B in the middle"
    assert abs(float(at("#dropDistance").text_content()) - 8.477e-6) < 1e-9
    at("#dropSwap").click()
    assert at("#dropX").text_content() == "0.050"
    assert "BC → AC → BC" in at("#dropOrder").text_content()
    assert at("#dropNow").text_content() == "A in the middle"
    at("#dropOffset").press("End")
    assert "right angle" in at("#dropRule").text_content()
    at("#dropZero").click()
    assert at("#dropNow").text_content() == "At rest"
    assert float(at("#dropDistance").text_content()) == 1
    at("#dropPlane").check()
    at("#dropSides").check()


def push(page):
    at = page.locator
    at(".tryLinks a[href='#response']").click()
    assert page.url.endswith("#response")

    def counts():
        return [at("#"+key+"Chance").text_content() for key in ("classical", "quantum")]

    def frames():
        return [at("#"+key+"Disk").evaluate("e=>e.toDataURL()") for key in ("classical", "quantum")]

    assert counts() == ["94.63%", "89.87%"]
    assert "+127.3" in at("#pushReport").text_content()
    assert len(set(frames())) == 2
    at("#matchSpread").check()
    assert len(set(frames())) == 1 and counts() == ["89.87%"]*2
    assert at("#quantumCurve").get_attribute("d") == at("#classicCurve").get_attribute("d")
    at("#matchSpread").uncheck()
    at("#pushMagnitude").press("Home")
    assert counts() == ["50.00%"]*2
    at("#pushMagnitude").press("End")
    at("#pushAngle").press("Home")
    assert counts() == ["5.37%", "10.13%"]
    dial = at("#aimPad")
    box = dial.bounding_box()
    dial.click(position={"x": box["width"]*.5, "y": box["height"]*.25})
    assert abs(float(at("#pushAngle").input_value())-90) <= 2
    assert .5 < float(at("#pushMagnitude").input_value()) < .65
    at("#pushZero").click()
    assert counts() == ["50.00%"]*2
    at("#pushPlay").click()
    page.wait_for_function("Number(document.querySelector('#pushSeek').value) > .04")
    at("#pushPlay").click()
    at("#restorePush").click()
    assert counts() == ["94.63%", "89.87%"]
    at("#bestPush").click()
    assert counts()[1] == "90.92%" and "0.6155" in at("#maxReport").text_content()
    at("#capMargin").press("End")
    assert counts()[1] == "17.89%" and "17.89%" in at("#maxReport").text_content()
    at("#pushAngle").press("End")
    assert float(counts()[1][:-1]) < 1
    at("#bestPush").click()
    assert counts()[1] == "17.89%"
    at("#restorePush").click()
    assert counts() == ["94.63%", "89.87%"]
    at("#pushOrbit").click()
    assert at("#scenario").input_value() == "push"
    assert at("#pushReturn").is_visible() and at("#orbitWarning").is_hidden()
    at("#seek3d").press("Home")
    assert [at("#len"+k).text_content() for k in ("AB", "BC", "CA")] == ["4.000"]*3
    at("#seek3d").press("End")
    assert at("#lenBC").text_content() == "6.713"
    assert at("#lenCA").text_content() == "2.000"
    at("#restore3d").click()
    assert at("#pushReturn").is_hidden()


def wave(page):
    at = page.locator
    assert at("#title3d").text_content() == "Three bodies, two arrows."
    assert at("#turning a").first.get_attribute("href") == "moving-plane.pdf"
    for paper in ("first-syzygy", "steering", "precession"):
        assert at(f'a[href="docs/{paper}.pdf"]').count() == 1
    assert "exactly one starting offset" in at(".evidence").text_content()
    assert "Uniqueness is open" not in at("#lineup").text_content()
    assert at("#applications").get_attribute("open") is None
    at(".tryLinks a[href='#quantum']").click()
    assert page.url.endswith("#quantum")
    panel = at("#waveMap")
    panel.scroll_into_view_if_needed()
    page.wait_for_function("""() => document.querySelector('#waveMap').getContext('2d')
        .getImageData(210,210,1,1).data[3] === 255""")

    def pixels():
        return panel.evaluate("e=>e.toDataURL()")

    def readings():
        return [at("#wave"+i).text_content() for i in "AB"]

    start = pixels()
    assert readings() == ["50.00%", "50.00%"]
    for name in ("Minus", "Mix", "Plus"):
        at("#wave"+name).check()
        assert pixels() == start
    at("#wavePeak").click()
    assert readings() == ["63.64%", "36.36%"]
    assert "0.13 percentage points" in at("#waveBound").text_content()
    assert "2.538" in at("#waveTime").text_content()
    first = pixels()
    assert first != start
    at("#waveMinus").check()
    assert readings() == ["36.36%", "63.64%"]
    assert pixels() not in (start, first)
    at("#waveOpposite").click()
    assert readings() == ["63.64%", "36.36%"] and pixels() == first
    at("#waveMix").check()
    assert pixels() == start
    at("#waveSeek").press("End")
    assert readings() == ["50.00%", "50.00%"] and pixels() == start
    at("#wavePlus").check()
    assert "0.48 percentage points" in at("#waveBound").text_content()
    at("#waveZero").click()
    at("#wavePlay").click()
    page.wait_for_function("Number(document.querySelector('#waveSeek').value) > .04")
    at("#wavePlay").click()
    assert at("#wavePlay").get_attribute("title") == "Play wave"
    assert pixels() != start
    at("#waveZero").click()

    pick = at("#waveCursor")
    pick.scroll_into_view_if_needed()
    box = pick.bounding_box()
    pick.click(position={"x": box["width"]*.72, "y": box["height"]*.8})
    assert at("#shapeReport").text_content() == "C nearer A."
    # The top of the map has A=B. The last valid 3D run must survive.
    pick.press("Home")
    for _ in range(17):
        pick.press("ArrowUp")
    at("#launchShape").click()
    assert at("#shapeWarning").is_visible()
    assert at("#scenario").input_value() == "tilt" and at("#orbitWarning").is_hidden()
    for key, report in (("Home", "Same distance."), ("ArrowLeft", "C nearer B.")):
        pick.press(key)
        assert at("#shapeReport").text_content() == report
    assert "1.99" in at("#shapeGain").text_content() and at("#shapeWarning").is_hidden()
    at("#launchShape").click()
    assert at("#scenario").input_value() == "push"
    assert at("#waveTrace").is_checked() and at("#pushBack").get_attribute("href") == "#quantum"
    at("#seek3d").press("Home")
    assert abs(float(at("#orbitMarker").get_attribute("cx"))-188) < .01
    assert abs(float(at("#orbitMarker").get_attribute("cy"))-200) < .01
    assert float(at("#lenCA").text_content()) > float(at("#lenBC").text_content())
    at("#restore3d").click()
    at("#waveTrace").uncheck()
    at("#waveTrace").check()
    trace = at("#orbitOutline").get_attribute("d")
    assert len(trace) > 400 and at("#orbitMarker").is_visible()
    at("#scenario").select_option("ring")
    assert trace != at("#orbitOutline").get_attribute("d")
    assert abs(float(at("#orbitMarker").get_attribute("cx"))-200) < .01
    assert "Equilateral" in at("#traceNote").text_content()
    assert pixels() == start
    at("#restore3d").click()
    at("#waveTrace").uncheck()
    assert at("#orbitMarker").is_hidden() and not at("#orbitOutline").get_attribute("d")
    with page.expect_download() as save:
        at("#waveCsv").click()
    with save.value.path().open(newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 511 and float(rows[-1]["t"]) == 10.2
    assert round(float(rows[127]["P_AC_shorter_plus_i"]), 4) == .6364
    for row in rows:
        assert abs(float(row["P_AC_shorter_plus_i"])+float(row["P_AC_shorter_minus_i"])-1) < 1e-14
        assert float(row["P_mixture"]) == .5 and float(row["error_radius"]) < .005
    assert at("#applications").get_attribute("open") is None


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
    lineup(page)
    push(page)
    wave(page)
    at(".tryLinks a[href='#laser']").click()
    assert page.url.endswith("#laser")
    assert "952 of 963" in at("#laserVerdict").text_content()
    assert at("#laserScores tr:nth-child(2) td").all_text_contents() == ["70.8 m","184 m"]
    assert at("#laserScores tr:nth-child(3) td").all_text_contents() == ["0.44 m","1.52 m"]
    assert at("#laserRange").text_content() == "383,539.517 km"
    assert at("#flightTime").text_content() == "2.5587002 s"
    assert at("#reflector").text_content() == "Apollo 15"
    assert "539 of 963" in at("#guarantee").text_content()
    def allowance(metres, count):
        at("#missAllowance").fill(str(metres))
        text = at("#guarantee").text_content()
        assert f"{2*metres} m on {count} of 963" in text
        assert ("no longer" in text) == (count < 482)
    allowance(35, 482)
    allowance(36, 481)
    allowance(0, 952)
    allowance(10, 539)
    at("#pulsePlay").click()
    page.wait_for_function("""() => {
      const p = document.getElementById('lightSpot');
      return new DOMMatrix(getComputedStyle(p).transform).e > 100;
    }""")
    at("#nextLaser").click()
    assert at("#pulsePlay").text_content() == "Replay pulse"
    assert at("#laserSeek").input_value() == "930"
    at("#previousLaser").click()
    assert at("#laserSeek").input_value() == "929"
    at("#annualStart").check()
    assert "960 of 963" in at("#laserVerdict").text_content()
    assert "824 of 963" in at("#guarantee").text_content()
    allowance(111, 482)
    allowance(112, 480)
    allowance(10, 824)
    assert "25 times" in at("#laserScope").text_content()
    assert at("#laserScores tr").first.locator("td").all_text_contents() == ["—", "—"]
    assert at("#laserScores tr:nth-child(2) td").all_text_contents() == ["224 m","230 m"]
    at("#monthlyStart").check()
    assert "952 of 963" in at("#laserVerdict").text_content()
    at("#showException").click()
    assert at("#laserSeek").input_value() == "321"
    assert at("#laserScores tr:nth-child(2) td").last.text_content() == "0.11 m"
    assert at("#laserScores tr:nth-child(3) td").last.text_content() == "0.13 m"
    at("#laserSeek").press("Home")
    assert at("#previousLaser").is_disabled()
    at("#laserSeek").press("End")
    assert at("#nextLaser").is_disabled()
    assert at("#reflector").text_content() == "Lunokhod 2"
    with page.expect_download() as download:
        at("#laserCsv").click()
    with download.value.path().open(newline="",encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    assert len(records) == 963 and records[928]["round_trip_0.1ps"] == "25587002420808"
    assert sum(row["one_start_earth_moon_m"]=="" for row in records)==25
    assert abs(float(records[928]["measured_m"])-383539517.4293) < .0001
    assert sum(abs(float(row["de440_m"])-float(row["measured_m"])) <
               abs(float(row["sun_earth_moon_m"])-float(row["measured_m"])) for row in records) == 952
    at("#laser a[href='#planets']").click()
    assert page.url.endswith("#planets")
    assert at("#planets a[href='lunar-forecast.pdf']").is_visible()
    assert "963 readings on 67 dates" in at("#stationTitle").text_content()
    def scores(key):
        return at(f"#planetScores [data-model='{key}'] td").all_text_contents()
    assert scores("three") == ["70.852 m", "243.162 m"]
    assert scores("reduced") == ["0.445 m", "1.131 m"]
    assert scores("reference") == ["0.443 m", "1.137 m"]
    assert "0.96 mm" in at("#pairResult").text_content()
    assert at("#maxRange").text_content() == "2.53 cm"
    assert at("#maxSpace").text_content() == "9.74 cm"
    at("#planetAnnual").check()
    assert scores("reduced")[0] == "0.466 m" and at("#maxSpace").text_content() == "3.54 m"
    at("#stationChoice").select_option("Apache Point")
    assert "131 readings on 23 dates" in at("#stationTitle").text_content()
    at("#orbitSource").select_option("inpop21a")
    assert scores("reduced")[0] == "0.503 m"
    assert scores("reference")[0] == "0.541 m"
    at("#planetMonthly").check()
    assert scores("reduced")[0] == "0.535 m"
    at("#orbitSource").select_option("de440")
    assert scores("reduced")[0] == "0.476 m"
    at("#stationChoice").select_option("Grasse")
    at("#planets a[href='#moon']").click()
    assert page.url.endswith("#moon")
    at(".tryLinks a[href='#jupiter']").click()
    assert page.url.endswith("#jupiter")
    assert at("#skyEvent option").count() == 100 and at("#skyEvent").input_value() == "82"
    assert at("#skyOrder").text_content() == "Europa in front of Io"
    assert at("#skyScores .chosen td").all_text_contents() == ["51.47 mas", "2.62 mas"]
    assert "119.18 mas" in at("#skyMiss").text_content()
    matching = at("#skyFront").get_attribute("transform")
    at("#dropSolar").check()
    assert "508.02 mas" in at("#skyMiss").text_content()
    assert at("#skyScores .chosen td").all_text_contents() == ["84.91 mas", "610.26 mas"]
    assert matching != at("#skyFront").get_attribute("transform")
    at("#allSolar").check()
    assert at("#skyScores .chosen td").first.text_content() == "51.31 mas"
    at("#shareSolar").check()
    assert matching == at("#skyFront").get_attribute("transform")
    at("#skyPlay").click()
    page.wait_for_function("()=>{const t=Number(document.querySelector('#skySeek').value);return t>-119&&t<0}")
    at("#skyPlay").click()
    assert at("#skyObserved").is_hidden()
    assert matching != at("#skyFront").get_attribute("transform")
    at("#skyZero").click()
    assert at("#skyObserved").is_visible() and at("#skySeek").input_value() == "0"
    at("#skyEvent").select_option("0")
    assert at("#skyBack").is_disabled() and "23:43:08.80" in at("#skyTime").text_content()
    at("#skyNext").click()
    assert at("#skyEvent").input_value() == "1"
    at("#skyBack").click()
    assert at("#skyEvent").input_value() == "0"
    at("#skyEvent").select_option("99")
    assert at("#skyNext").is_disabled()
    at("#sharedRule summary").click()
    assert at('#jupiter a[href$="/docs/shared-gravity-history.md"]').is_visible()
    assert at("#centerWorst").text_content() == "56.25%"
    assert at("#sharedWorst").text_content() == "47.0588%"
    at("#jupiterSize").click()
    assert at("#radiusValue").text_content() == "0.2383%"
    assert at("#centerWorst").text_content() == "0.4771%"
    assert at("#sharedWorst").text_content() == "0.4765%"
    assert at("#sharedFraction").text_content() == "99.99943%"
    at("#skyRadius").press("End")
    assert at("#centerWorst").text_content() == "261%"
    assert at("#sharedWorst").text_content() == "99.4475%"
    at("#skyRadius").press("Home")
    assert at("#centerWorst").text_content() == "0%"
    assert at("#sharedWorst").text_content() == "0%" and at("#sharedFraction").text_content() == "100%"
    at("#sharedRule summary").click()
    at("#skyEvent").select_option("82")
    at(".tryLinks a[href='#weigh']").click()
    assert page.url.endswith("#weigh")
    first = at("#estimates tr").first
    first.wait_for()
    assert first.locator("td").all_text_contents() == ["1", "0.999981", "0.999983"]
    assert at("#forecastCount").text_content() == "Next 538 frames"
    assert at("#positionMiss").text_content() == "0.000291"
    assert at("#lengthMiss").text_content() == "0.000163"
    at("#accelerating").check()
    assert first.locator("td").all_text_contents() == ["1", "0.999981", "1.185905"]
    assert at("#positionMiss").text_content() == "2.017522"
    assert at("#lengthMiss").text_content() == "0.000163"
    at("#weighSwap").click()
    assert at("#scenario").input_value() == "ring"
    assert "total near 3.0000" in at("#weighStory").text_content()
    assert at("#forecastCheck").is_hidden()
    at("#accelerating").uncheck()
    assert first.locator("td").all_text_contents() == ["1", "—", "0.999987"]
    at("#weighSwap").click()
    assert at("#scenario").input_value() == "tilt"
    assert at("#forecastCheck").is_visible()
    assert at("#twoError").text_content() == "19,815 km"
    assert at("#threeError").text_content() == "0.90 km"
    assert at("#planetError").text_content() == "6.26 cm"
    at("#residualView").click()
    assert "7.11 cm" in at("#offsetLegend").text_content()
    sky = at("#moonSky")
    def lunar_pixels():
        page.evaluate("()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r(0))))")
        return sky.evaluate("e=>e.toDataURL()")
    snapshot = lunar_pixels()
    sky.press("ArrowLeft")
    assert lunar_pixels() != snapshot
    at("#extraPlanet").select_option("Venus")
    assert at("#planetShift").text_content() == "135.57 m"
    assert at("#planetError").text_content() == "1,023.02 m"
    assert at("#orbitLegend").is_hidden()
    at("#extraPlanet").select_option("Mars")
    assert at("#planetShift").text_content() == "21.00 m"
    at("#extraPlanet").select_option("reduced")
    at("[data-day='7']").click()
    assert at("#threeError").text_content() == "0.17 km"
    assert at("[data-day='7']").get_attribute("aria-pressed") == "true"
    at("[data-day='14']").click()
    assert at("#twoError").text_content() == "19,433 km"
    assert at("#threeError").text_content() == "0.64 km"
    at("#moonView").click()
    assert at("#moonView").get_attribute("aria-pressed") == "true"
    assert at("#offsetLegend").is_hidden()
    at("#lunarSeek").press("Home")
    assert at("#threeError").text_content() == "0 km"
    assert at("#planetShift").text_content() == "0 m"
    assert at("#planetError").text_content() == "0 m"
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
        assert at(".findingLinks").bounding_box()["height"] < 62, w
        assert at(".lineupSketch").bounding_box()["width"] > 270, w
        assert scene.bounding_box()["height"] >= 300
        assert at("#waveMap").bounding_box()["height"] >= 170
        assert at("#wavePlay").bounding_box()["width"] >= 30
        assert at("#quantumDisk").bounding_box()["width"] >= 108
        assert at("#aimPad").bounding_box()["width"] >= 75
    page.set_viewport_size({"width":1360,"height":900})
    at("#otherLab").click()
    at("#spin").wait_for(state="visible")


def check(page):
    errors, network = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: network.append(r.url) if r.url.startswith("http") else None)
    page.set_default_timeout(5000)
    load(page)
    curve(page)
    detector(page)
    findings(page)
    orbit(page)
    at = page.locator
    ids = page.locator("[id]").evaluate_all("nodes=>nodes.map(n=>n.id)")
    assert len(ids) == len(set(ids)), "The experiments must have distinct element IDs."
    assert at("#readings #pushNote").text_content().strip()
    assert "equilateral" in at("#springKey").text_content()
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


def record(page, target, *, view="spin"):
    # Stream directly to ffmpeg. Never write individual frames to disk.
    page.set_viewport_size({"width": 1250, "height": 880})
    page.goto("about:blank")
    load(page)
    if view == "orbit":
        stage = page.locator("#simulation .stage")
        control = page.locator("#seek3d")
        times = [.55+i*.06 for i in range(81)]
    elif view == "wave":
        stage = page.locator("#quantum .waveLab")
        control = page.locator("#waveSeek")
        stage.scroll_into_view_if_needed()
        page.wait_for_function("""() => document.querySelector('#waveMap').getContext('2d')
            .getImageData(192,192,1,1).data[3] === 255""")
        times = [i*math.tau/(81*float(OMEGA)) for i in range(81)]
    else:
        page.locator("#otherLab").click()
        stage = page.locator("#experiment .stage")
        control = page.locator("#seek")
        times = [(i-40)/32 for i in range(81)]
    stage.scroll_into_view_if_needed()
    bounds = stage.bounding_box()
    with TemporaryDirectory(dir=target.parent) as temp:
        result = Path(temp) / (view+".webp")
        cmd = ["ffmpeg", "-loglevel", "error", "-threads", "1", "-filter_threads", "1",
               "-f", "image2pipe", "-framerate", "12", "-i", "pipe:0", "-vf", "scale=760:-2",
               "-threads", "1", "-c:v", "libwebp_anim", "-quality", "60" if view == "orbit" else "78",
               "-loop", "0", str(result)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
            for time in times:
                control.evaluate("""(input,t)=>{
                    input.value=t;
                    input.dispatchEvent(new Event('input'));
                }""", time)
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
    parser.add_argument("--wave-preview", type=Path, help="Record the evolving probability density")
    args = parser.parse_args()
    if any(p and p.suffix.lower() != ".webp" for p in [args.preview, args.orbit_preview, args.wave_preview]):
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
            record(page, args.orbit_preview, view="orbit")
        if args.wave_preview:
            record(page, args.wave_preview, view="wave")
        browser.close()


if __name__ == "__main__":
    main()
