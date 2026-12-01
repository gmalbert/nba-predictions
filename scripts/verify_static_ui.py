"""Compare the built site and Streamlit with the same data and browser settings."""

from contextlib import ExitStack, contextmanager
from io import BytesIO
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.request import urlopen

from PIL import Image, ImageChops
from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parent.parent
REFERENCE = """
import json, runpy, sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

data = Path('dist/data').resolve()
with TemporaryDirectory() as app:
    with ZipFile(data / 'pages.zip') as bundle:
        bundle.extractall(app)
    sys.path.insert(0, app)
    from browser import configure
    configure(app, lambda name: (data / name).read_text(encoding='utf-8'),
              json.loads((data / 'catalog.json').read_text(encoding='utf-8')))
    sys.argv[2] = str(Path(app) / 'predictions.py')
    runpy.run_module('streamlit', run_name='__main__', alter_sys=True)
"""


@contextmanager
def serve(command, log):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}/"
    with log.open("w+", encoding="utf-8") as output:
        server = subprocess.Popen([*command, str(port)], cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = monotonic() + 35
            while monotonic() < deadline and server.poll() is None:
                try:
                    with urlopen(url, timeout=2):
                        break
                except OSError:
                    sleep(0.2)
            else:
                output.seek(0)
                raise RuntimeError(f"Preview failed to start.\n{output.read()}")
            yield url
        finally:
            server.terminate()
            server.wait(timeout=10)


def wait_for_page(page, heading):
    page.get_by_role("heading", name=heading).first.wait_for(timeout=120000)
    page.wait_for_function("window.prerenderReady === true", timeout=120000)
    page.get_by_role("button", name="Stop", exact=True).wait_for(state="hidden")


def capture(page):
    page.bring_to_front()
    page.evaluate("Promise.all([document.fonts.ready, ...Array.from(document.images, img => img.decode().catch(() => {}))])")
    page.evaluate("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    return Image.open(BytesIO(page.screenshot(animations="disabled"))).convert("RGB")


def compare(static, reference, caption):
    actual, expected = capture(static), capture(reference)
    difference = ImageChops.difference(actual, expected)
    bounds = difference.getbbox()
    red, green, blue = difference.split()
    max_channel = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    pixels = actual.width * actual.height - max_channel.histogram()[0]
    # Chromium can round antialiased border channels one level in either direction.
    if max_channel.getextrema()[1] > 1 or pixels > actual.width * actual.height // 10000:
        if directory := os.environ.get("NBA_SITE_PARITY_ARTIFACTS"):
            output = Path(directory)
            output.mkdir(parents=True, exist_ok=True)
            name = caption.replace(" ", "-").lower()
            actual.save(output / f"{name}-actual.png")
            expected.save(output / f"{name}-expected.png")
        raise AssertionError(f"{caption} differs from Streamlit in {bounds} with per-channel ranges {difference.getextrema()}")
    detail = f" ({pixels} antialiased pixels rounded by one level)" if pixels else ""
    print(f"Visual match: {caption}{detail}", flush=True)


def verify_print_menu(page):
    page.evaluate("window.print = () => { window.printInvoked = true }")
    trigger = page.get_by_role("button", name="Main menu", exact=True)
    popover = page.get_by_test_id("stMainMenuPopover")
    print_item = popover.get_by_role("menuitem", name="Print", exact=True)

    trigger.press("Enter")
    expect(popover).to_have_text("Print")
    expect(print_item).to_be_focused()
    print_item.press("Escape")
    expect(popover).to_be_hidden()
    expect(trigger).to_be_focused()

    trigger.press("Enter")
    print_item.press("Enter")
    page.wait_for_function("window.printInvoked === true")
    expect(popover).to_be_hidden()


def verify(browser, static_url, reference_url, viewport):
    mobile = viewport["width"] < 768
    with browser.new_context(viewport=viewport, reduced_motion="reduce", is_mobile=mobile, has_touch=mobile) as context:
        static = context.new_page()
        reference = context.new_page()
        sockets = []
        static.on("websocket", lambda socket: sockets.append(socket.url))
        for page, url in ((static, static_url), (reference, reference_url)):
            page.goto(url, wait_until="domcontentloaded")
            wait_for_page(page, "Explore")
        compare(static, reference, f"Home at {viewport['width']}px")
        verify_print_menu(static)
        if mobile:
            assert not sockets, sockets
            return

        for page in (static, reference):
            page.get_by_role("link", name="Standings", exact=True).first.click()
            wait_for_page(page, "Standings")
            page.get_by_test_id("stDataFrame").locator("canvas").first.wait_for()
            page.mouse.move(0, 0)
        compare(static, reference, "Standings grid")

        for page in (static, reference):
            page.get_by_text("Division", exact=True).click()
            page.get_by_text("Atlantic", exact=True).first.wait_for()
            page.mouse.move(0, 0)
        compare(static, reference, "Division selection")
        assert not sockets, sockets


def main():
    static = ["node", "node_modules/vite/bin/vite.js", "preview", "--host", "127.0.0.1", "--strictPort", "--port"]
    reference = [sys.executable, "-c", REFERENCE, "run", "predictions.py", "--server.headless", "true",
                 "--server.address", "127.0.0.1", "--browser.gatherUsageStats", "false", "--server.port"]
    with TemporaryDirectory() as folder, ExitStack() as stack:
        logs = Path(folder)
        static_url = stack.enter_context(serve(static, logs / "static.log"))
        reference_url = stack.enter_context(serve(reference, logs / "streamlit.log"))
        playwright = stack.enter_context(sync_playwright())
        browser = playwright.chromium.launch()
        try:
            for viewport in ({"width": 1440, "height": 900}, {"width": 390, "height": 844}):
                verify(browser, static_url, reference_url, viewport)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
