"""Open the service's persistent Patchright profile for manual sign-in."""

import os
import time
from pathlib import Path

from patchright.sync_api import Error, sync_playwright


def main() -> None:
    profile_directory = Path(os.environ.get("BROWSER_PROFILE_DIR", "data/browser-profile"))
    profile_directory.mkdir(parents=True, exist_ok=True)
    profile_directory.chmod(0o700)

    with sync_playwright() as playwright_driver:
        try:
            browser_context = playwright_driver.chromium.launch_persistent_context(
                user_data_dir=str(profile_directory.resolve()),
                channel="chrome",
                headless=False,
            )
        except Error as exc:
            raise SystemExit(
                "Could not open the browser profile. Stop the app or any Chrome "
                "process using this profile, then try again."
            ) from exc

        print(f"Opened the internet-use browser profile at {profile_directory.resolve()}.")
        print("Sign in to the sites you need, then close all browser windows or press Ctrl+C.")
        try:
            while True:
                try:
                    open_pages = browser_context.pages
                    if not any(not open_page.is_closed() for open_page in open_pages):
                        break
                except Error:
                    break
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            try:
                browser_context.close()
            except Error:
                # The windows were already closed by hand, which is the point.
                pass


if __name__ == "__main__":
    main()
