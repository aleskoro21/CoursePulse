"""Capture the aggregate funnel dashboard for the public README."""

import os
from pathlib import Path

from playwright.sync_api import sync_playwright

APP_URL = os.getenv("COURSEPULSE_APP_URL", "http://127.0.0.1:8501")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCREENSHOT_PATH = PROJECT_ROOT / "assets" / "dashboard.png"


def main() -> None:
    """Open the running app and save a stable 1440 x 1000 screenshot."""
    SCREENSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(
            viewport={"width": 1440, "height": 1000},
            device_scale_factor=1,
            reduced_motion="reduce",
        )
        page.goto(APP_URL, wait_until="networkidle", timeout=60_000)
        page.get_by_role("heading", name="CoursePulse", exact=True).wait_for(
            timeout=30_000
        )
        page.locator('[data-testid="stPlotlyChart"]').first.wait_for(timeout=30_000)
        page.get_by_role("radio", name="Обзор", exact=True).check(force=True)
        page.locator('[data-testid="stMetric"]').first.wait_for(timeout=30_000)
        visible_text = page.locator("body").inner_text()
        forbidden_fragments = (
            "/Users/",
            "/home/",
            "Traceback",
            "ModuleNotFoundError",
            "База данных недоступна",
            "Модель недоступна",
            "id_student",
            "ID студента",
        )
        leaked = [item for item in forbidden_fragments if item in visible_text]
        if leaked:
            raise RuntimeError(
                f"Dashboard contains forbidden public text: {', '.join(leaked)}"
            )
        page.add_style_tag(
            content="""
                *, *::before, *::after {
                    animation: none !important;
                    caret-color: transparent !important;
                    scroll-behavior: auto !important;
                    transition: none !important;
                }
                [data-testid="stStatusWidget"],
                [data-testid="stToolbar"] {
                    display: none !important;
                }
            """
        )
        page.screenshot(path=SCREENSHOT_PATH)
        browser.close()


if __name__ == "__main__":
    main()
