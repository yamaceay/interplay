"""Open the built site in a real browser and use it, as a visitor would.

    uv run --group site playwright install chromium            # not needed with --chrome
    uv run python site/build.py && uv run --group site python site/check.py [--shots DIR] [--chrome]

--chrome uses the installed Google Chrome. Needs the network: Python itself comes from a CDN.
"""
import asyncio
import functools
import http.server
import pathlib
import sys
import threading

from playwright.async_api import async_playwright

OUT = pathlib.Path(__file__).resolve().parent.parent / "_site"
SHOTS = pathlib.Path(sys.argv[sys.argv.index("--shots") + 1]) if "--shots" in sys.argv else None
SLOW = 60_000                                  # Python has to download first


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


async def main():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=OUT))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base, problems = f"http://127.0.0.1:{server.server_port}/", []

    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome" if "--chrome" in sys.argv else None)
        context = await browser.new_context()        # shared, so Python is downloaded once
        room = asyncio.Semaphore(4)                  # pages running Python at the same time

        async def visit(path, phone=False):
            page = await context.new_page()
            await page.set_viewport_size({"width": 390, "height": 844} if phone else {"width": 1280, "height": 900})
            await page.emulate_media(color_scheme="dark" if phone else "light")
            page.set_default_timeout(15_000)
            page.on("pageerror", lambda e: problems.append(f"{path}: {e}"))
            page.on("console", lambda m: problems.append(f"{path}: {m.text}") if m.type == "error" else None)
            await page.goto(base + path)
            return page

        async def healthy(page, name):
            """No leaked JavaScript values, no error text, nothing wider than the screen."""
            text = await page.inner_text("body")
            for bad in ("[object", "undefined", "NaN", "\nfalse", "\nnull"):
                assert bad not in text, f"{name}: {bad!r} on the page"
            assert await page.locator("p.error:visible, .py-state.failed").count() == 0, f"{name}: shows an error"
            extra = await page.evaluate("document.documentElement.scrollWidth - innerWidth")
            assert extra <= 0, f"{name}: {extra}px too wide"
            if SHOTS:
                SHOTS.mkdir(parents=True, exist_ok=True)
                await page.evaluate("scrollTo(0, 0)")
                await page.screenshot(path=SHOTS / f"{name}.png", full_page=True)

        async def experiments(name, phone=False):
            page = await visit("experiments.html", phone)
            for part in ("#kindness .matrix", "#fairness .matrix", "#threats .tree", "#trust .facts", "#patience .verdict", "#split .plot", "#detective .bars"):
                await page.wait_for_selector(part, timeout=SLOW)
            await page.locator("#kindness input[type=range]").fill("0.5")
            await page.wait_for_selector("#kindness .verdict:has-text('both Premium')")
            await page.select_option("#fairness select >> nth=1", "envy")
            await page.wait_for_selector("#fairness .band-head :text-is('Envy')")
            await page.locator("#fairness input[type=range]").fill("0.5")
            await page.wait_for_selector("#fairness .verdict:has-text('Stable: Fair / Reject greedy.')")
            await page.locator("#threats input[type=range]").fill("0.5")
            await page.wait_for_selector("#threats .verdict:has-text('It ends with: Fair → Accept.')")
            assert "71%" in await page.inner_text("#trust")
            await page.locator("#patience input[type=range]").fill("0.8")
            await page.wait_for_selector("#patience .verdict:has-text('threat is empty')")
            for k, move in enumerate((0, 1, 0, 0, 1), 1):
                await page.click(f'#detective [data-move="{move}"]')
                await page.wait_for_selector(f"#detective .verdict:has-text('After {k} round')")
            await page.check("#detective input[type=checkbox]")
            await page.wait_for_selector("#detective :text('Best now')")
            for part in await page.locator("select").all():       # every choice of every control
                values = await part.evaluate("s => [...s.options].map(o => o.value)")
                for v in values[::-1]:
                    if await part.is_visible():
                        await part.select_option(v)
                        await page.wait_for_timeout(60)
            await page.wait_for_timeout(1500)
            await healthy(page, name)

        async def playground():
            page = await visit("playground.html")
            await page.wait_for_selector("#panel .facts", timeout=SLOW)
            await healthy(page, "playground")
            for tab, sign in (("Kindness", ".matrix"), ("Fairness", ".matrix"), ("Trust", ".facts"), ("Patience", ".verdict"), ("Split the gains", ".plot")):
                await page.click(f"#tabs >> text={tab}")
                await page.wait_for_selector(f"#panel .band-chart ~ * {sign}, #panel .band-chart ~ {sign}")
                if tab == "Patience":
                    await page.wait_for_selector("#panel :text('Only at exactly 0.25')")
                await healthy(page, "playground-" + tab.split()[0].lower())
            for name in await page.eval_on_selector("#picker select", "s => [...s.options].map(o => o.value).filter(Boolean)"):
                await page.select_option("#picker select", name)
                await page.wait_for_timeout(250)
            await page.select_option("#picker select", "price_war")
            first = page.locator("#table td input.a").first
            await first.fill("")
            await page.wait_for_selector("#status.error")
            await page.click("text=Add row")
            await first.fill("9")
            await page.wait_for_timeout(700)
            await healthy(page, "playground-edited")
            copy = await visit("playground.html" + page.url.partition("playground.html")[2])
            assert await copy.locator("#table td input.a").first.input_value() == "9", "a link must keep the game"
            assert await copy.locator("#table tr").count() == 4

        async def lesson(name):
            page = await visit("tutorials/" + name)
            recorded = await page.locator(".output").all_text_contents()
            await page.locator(".run").last.click()                # runs everything above it too
            await page.wait_for_function("[...document.querySelectorAll('.cell .state')].every(s => s.textContent === 'Ran in your browser')", timeout=SLOW)
            assert await page.locator(".output").all_text_contents() == recorded, f"{name}: the browser prints something else"
            await healthy(page, "lesson-" + name[:2])

        async def mistakes():
            page = await visit("tutorials/01-first-game.html")
            code, run = page.locator(".code").first, page.locator(".run").first
            await code.fill("while True: pass")
            await run.click()
            await page.wait_for_timeout(300)
            await run.click()
            await page.wait_for_selector(".state:has-text('Stopped')")
            await code.fill("1/0")
            await run.click()
            await page.wait_for_selector(".output.error:has-text('ZeroDivisionError')", timeout=SLOW)

        async def plain():
            for name in ("index", "tutorials", "reference"):
                for phone in (False, True):
                    await healthy(await visit(name + ".html", phone), name + "-phone" * phone)

        async def in_turn(job):
            async with room:
                await job

        jobs = [experiments("experiments"), experiments("experiments-phone", phone=True), playground(), mistakes(), plain(),
                *(lesson(q.name) for q in sorted((OUT / "tutorials").glob("*.html")))]
        results = await asyncio.gather(*map(in_turn, jobs), return_exceptions=True)
        problems += [f"{type(e).__name__}: {e}" for e in results if e]
        await browser.close()
    print("\n".join(dict.fromkeys(problems)) or "the site works")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
