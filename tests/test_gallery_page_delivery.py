"""Gallery pages reach the browser without Gradio re-checking every thumbnail."""

import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from starlette.requests import Request

from ruinedfooocus.features.gallery import imagebrowser


def http_request(path="/gradio_api/queue/join", headers=(), root_path=""):
    scope = {
        "type": "http",
        "method": "POST",
        "scheme": "http",
        "server": ("127.0.0.1", 7860),
        "path": path,
        "root_path": root_path,
        "query_string": b"",
        "headers": [(name.encode(), value.encode()) for name, value in headers],
    }
    return SimpleNamespace(request=Request(scope))


class GalleryPageDeliveryTests(unittest.TestCase):
    def test_thumbnails_become_absolute_file_urls_for_the_requesting_browser(self):
        items = [(r"C:\cache\uploads\ab\x y.webp", "x y.png")]
        urls = imagebrowser.public_file_urls(items, http_request())
        self.assertEqual(
            urls,
            [
                (
                    "http://127.0.0.1:7860/gradio_api/file=C%3A%5Ccache%5Cuploads%5Cab%5Cx%20y.webp",
                    "x y.png",
                )
            ],
        )
        # Gradio passes an http(s) URL through instead of re-checking the file.
        from gradio_client.utils import is_http_url_like

        self.assertTrue(is_http_url_like(urls[0][0]))

    def test_proxy_host_and_scheme_are_used(self):
        request = http_request(
            headers=(("x-forwarded-host", "gallery.example"), ("x-forwarded-proto", "https"))
        )
        url = imagebrowser.public_file_urls([("/tmp/a.webp", "a")], request)[0][0]
        self.assertTrue(url.startswith("https://gallery.example/gradio_api/file="), url)

    def test_without_a_request_paths_are_kept(self):
        items = [("/tmp/a.webp", "a")]
        self.assertIs(imagebrowser.public_file_urls(items, None), items)
        self.assertIs(imagebrowser.public_file_urls(items, SimpleNamespace(request=None)), items)

    def test_next_page_is_warmed_once_and_the_newest_request_wins(self):
        browser = imagebrowser.ImageBrowser.__new__(imagebrowser.ImageBrowser)
        started, release, warmed = threading.Event(), threading.Event(), []

        def snapshot(connection, page, search, size):
            started.set()
            release.wait(5)
            return 1, 9, page, [(f"page-{page}.png",)]

        class Batch:
            def __enter__(self):
                return warmed.append

            def __exit__(self, *error):
                return False

        with (
            patch("ruinedfooocus.features.gallery.index_store.index_connection") as connection,
            patch("ruinedfooocus.features.gallery.index_store.page_snapshot", snapshot),
            patch(
                "ruinedfooocus.features.gallery.thumbnails.grid_thumbnail_batch",
                lambda cache: Batch(),
            ),
        ):
            connection.return_value.__enter__.return_value = object()
            browser._warm_page(2, "", 100, "cache")
            self.assertTrue(started.wait(5))
            # Requests while one runs replace each other; only the newest runs next.
            browser._warm_page(3, "", 100, "cache")
            browser._warm_page(4, "", 100, "cache")
            release.set()
            deadline = time.monotonic() + 5
            while browser._warming and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertFalse(browser._warming)
        self.assertEqual(warmed, ["page-2.png", "page-4.png"])

    def test_retiring_worker_cannot_clear_its_replacement(self):
        browser = imagebrowser.ImageBrowser.__new__(imagebrowser.ImageBrowser)
        pending = []
        lock = threading.Lock()
        replaced = False

        class HandoffLock:
            def __enter__(self):
                lock.acquire()

            def __exit__(self, *error):
                nonlocal replaced
                lock.release()
                if not replaced and not browser._warming:
                    # A request arrives after the old worker publishes its retirement.
                    replaced = True
                    browser._warm_page(3, "", 100, "cache")

        def thread(*, target, **kwargs):
            return SimpleNamespace(start=lambda: pending.append(target))

        browser._warm_lock = HandoffLock()
        with (
            patch("threading.Thread", side_effect=thread),
            patch("ruinedfooocus.features.gallery.index_store.index_connection"),
            patch(
                "ruinedfooocus.features.gallery.index_store.page_snapshot",
                return_value=(1, 9, 2, []),
            ) as snapshot,
            patch("ruinedfooocus.features.gallery.thumbnails.grid_thumbnail_batch"),
        ):
            browser._warm_page(2, "", 100, "cache")
            pending.pop()()
            browser._warm_page(4, "", 100, "cache")
            self.assertEqual(len(pending), 1)
            pending.pop()()
            self.assertEqual([call.args[1] for call in snapshot.call_args_list], [2, 4])
        self.assertFalse(browser._warming)


if __name__ == "__main__":
    unittest.main()
