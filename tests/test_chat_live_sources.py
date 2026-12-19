"""Chat downloads follow the publisher's current Hugging Face file (live_sources)."""

import hashlib
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import MappingProxyType
from unittest import mock

from ruinedfooocus.features.chat import live_sources

REPO = "publisher/Model-GGUF"
OLD_COMMIT = "1" * 40
NEW_COMMIT = "2" * 40
OLD_SHA = "a" * 64
PINNED_URL = f"https://huggingface.co/{REPO}/resolve/{OLD_COMMIT}/Model-Q4_K_M.gguf"


def listing(sha256, size, commit=NEW_COMMIT, filename="Model-Q4_K_M.gguf"):
    return {
        "repository": REPO,
        "commit": commit,
        "files": {filename: {"size": size, "sha256": sha256}},
    }


class LiveSourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.cache = Path(self.temp.name) / "cache"
        live_sources._failures.clear()
        patcher = mock.patch(
            "ruinedfooocus.features.chat.sampling_sources.offline_mode",
            side_effect=lambda offline=None: bool(offline),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(live_sources._failures.clear)

    def info(self, **extra):
        return {
            "url": PINNED_URL,
            "path": "path_llm",
            "filename": "Model-Q4_K_M.gguf",
            "size": 100,
            "sha256": OLD_SHA,
            **extra,
        }

    def test_missing_file_downloads_the_current_commit_and_hash(self):
        fetch = mock.Mock(return_value=listing("b" * 64, 120))
        result = live_sources.follow_live_source(
            self.info(), Path(self.temp.name) / "absent.gguf", cache_dir=self.cache, fetch=fetch
        )
        self.assertEqual(
            result["url"], f"https://huggingface.co/{REPO}/resolve/{NEW_COMMIT}/Model-Q4_K_M.gguf"
        )
        self.assertEqual((result["size"], result["sha256"]), (120, "b" * 64))
        self.assertEqual(result["live_source"]["replaced_sha256"], OLD_SHA)
        self.assertEqual(result["filename"], "Model-Q4_K_M.gguf")
        # A fresh cached listing answers the next request without the network.
        again = live_sources.follow_live_source(
            self.info(), None, cache_dir=self.cache, fetch=fetch
        )
        self.assertEqual(again["sha256"], "b" * 64)
        fetch.assert_called_once_with(REPO)

    def test_unchanged_file_only_moves_to_the_current_commit(self):
        fetch = mock.Mock(return_value=listing(OLD_SHA, 100))
        result = live_sources.follow_live_source(
            self.info(), None, cache_dir=self.cache, fetch=fetch
        )
        self.assertIn(NEW_COMMIT, result["url"])
        self.assertNotIn("replaced_sha256", result["live_source"])

    def test_renamed_file_is_found_by_its_pinned_hash(self):
        fetch = mock.Mock(return_value=listing(OLD_SHA, 100, filename="Model-Renamed-Q4_K_M.gguf"))
        result = live_sources.follow_live_source(
            self.info(), None, cache_dir=self.cache, fetch=fetch
        )
        self.assertTrue(result["url"].endswith("/Model-Renamed-Q4_K_M.gguf"))
        self.assertEqual(result["filename"], "Model-Q4_K_M.gguf")  # Local name kept.

    def test_unreachable_hub_keeps_the_pinned_link(self):
        fetch = mock.Mock(side_effect=OSError("no network"))
        info = self.info()
        self.assertIs(
            live_sources.follow_live_source(info, None, cache_dir=self.cache, fetch=fetch), info
        )
        # A failed lookup is not retried at once.
        live_sources.follow_live_source(info, None, cache_dir=self.cache, fetch=fetch)
        fetch.assert_called_once()

    def test_offline_or_unreachable_uses_the_last_listing_seen(self):
        live_sources.repository_record(
            REPO, cache_dir=self.cache, fetch=mock.Mock(return_value=listing("b" * 64, 120))
        )
        record_path = live_sources._record_path(REPO, self.cache)
        stale = json.loads(record_path.read_text(encoding="utf-8"))
        stale["checked"] = time.time() - 3 * live_sources.FRESH_SECONDS
        record_path.write_text(json.dumps(stale), encoding="utf-8")
        never = mock.Mock(side_effect=AssertionError("offline must not fetch"))
        offline = live_sources.follow_live_source(
            self.info(), None, cache_dir=self.cache, fetch=never, offline=True
        )
        self.assertEqual(offline["sha256"], "b" * 64)
        failing = mock.Mock(side_effect=OSError("down"))
        unreachable = live_sources.follow_live_source(
            self.info(), None, cache_dir=self.cache, fetch=failing
        )
        self.assertEqual(unreachable["sha256"], "b" * 64)
        failing.assert_called_once()

    def test_offline_without_a_listing_keeps_the_pin(self):
        never = mock.Mock(side_effect=AssertionError("offline must not fetch"))
        info = self.info()
        self.assertIs(
            live_sources.follow_live_source(
                info, None, cache_dir=self.cache, fetch=never, offline=True
            ),
            info,
        )

    def test_listing_without_a_hash_is_never_used(self):
        bad = {
            "repository": REPO,
            "commit": NEW_COMMIT,
            "files": {"Model-Q4_K_M.gguf": {"size": 5}},
        }
        info = self.info()
        self.assertIs(
            live_sources.follow_live_source(
                info, None, cache_dir=self.cache, fetch=mock.Mock(return_value=bad)
            ),
            info,
        )

    def test_existing_file_verifies_against_its_own_recorded_hash(self):
        target = Path(self.temp.name) / "Model-Q4_K_M.gguf"
        target.write_bytes(b"x" * 100)
        info = self.info()
        self.assertIs(live_sources.follow_live_source(info, target, cache_dir=self.cache), info)
        target.write_bytes(b"x" * 120)  # Downloaded earlier from the updated repository.
        live_sources.repository_record(
            REPO, cache_dir=self.cache, fetch=mock.Mock(return_value=listing("b" * 64, 120))
        )
        never = mock.Mock(side_effect=AssertionError("existing files never fetch"))
        result = live_sources.follow_live_source(info, target, cache_dir=self.cache, fetch=never)
        self.assertEqual((result["size"], result["sha256"]), (120, "b" * 64))
        self.assertEqual(result["url"], PINNED_URL)

    def test_history_keeps_hashes_after_another_update(self):
        live_sources.repository_record(
            REPO, cache_dir=self.cache, fetch=mock.Mock(return_value=listing("b" * 64, 120))
        )
        live_sources._record_path(REPO, self.cache).write_text(
            json.dumps(
                {
                    **live_sources.read_record(REPO, self.cache),
                    "checked": 0,
                }
            ),
            encoding="utf-8",
        )
        live_sources.repository_record(
            REPO, cache_dir=self.cache, fetch=mock.Mock(return_value=listing("c" * 64, 130))
        )
        self.assertTrue(live_sources.published_identity(PINNED_URL, 120, "b" * 64, self.cache))
        self.assertTrue(live_sources.published_identity(PINNED_URL, 130, "C" * 64, self.cache))
        self.assertFalse(live_sources.published_identity(PINNED_URL, 130, "d" * 64, self.cache))


class UpdatedArtifactTests(unittest.TestCase):
    """Repository + filename identity for a publisher's updated file."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        patcher = mock.patch(
            "ruinedfooocus.features.chat.sampling_sources.offline_mode",
            side_effect=lambda offline=None: bool(offline),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.cache = Path(self.temp.name) / "cache"
        self.model = Path(self.temp.name) / "Model-Q4_K_M.gguf"
        self.model.write_bytes(b"updated weights")
        self.sha = hashlib.sha256(b"updated weights").hexdigest()
        self.row = MappingProxyType(
            {
                "id": "existing:llm/Model-Q4_K_M.gguf",
                "catalogue_key": "llm/Model-Q4_K_M.gguf",
                "profile_id": "language:model",
                "companions": MappingProxyType({"image": ()}),
                "artifact": MappingProxyType(
                    {"bytes": 100, "sha256": OLD_SHA, "pinned_url": PINNED_URL}
                ),
            }
        )

    def record(self, sha256, size):
        live_sources.repository_record(
            REPO,
            cache_dir=self.cache,
            offline=False,
            fetch=mock.Mock(return_value=listing(sha256, size)),
        )

    def updated(self):
        return live_sources.updated_source_artifact(self.model, self.row, {}, cache_dir=self.cache)

    def test_publisher_file_keeps_profile_with_its_own_hash(self):
        self.record(self.sha, self.model.stat().st_size)
        row = self.updated()
        self.assertEqual(row["profile_id"], "language:model")
        self.assertEqual(row["id"], self.row["id"])
        self.assertEqual(row["artifact"]["sha256"], self.sha)
        self.assertEqual(row["artifact"]["bytes"], self.model.stat().st_size)
        self.assertEqual(row["artifact"]["reviewed_sha256"], OLD_SHA)
        self.assertEqual(row["identity_evidence"], "same_repository_filename_updated")

    def test_other_bytes_of_the_same_size_do_not_match(self):
        self.record("e" * 64, self.model.stat().st_size)
        self.assertIsNone(self.updated())

    def test_unlisted_size_is_not_even_hashed(self):
        self.record(self.sha, 999)
        with mock.patch(
            "ruinedfooocus.features.models.model_identity.cached_file_sha256",
            side_effect=AssertionError("must not hash"),
        ):
            self.assertIsNone(self.updated())

    def test_no_listing_means_no_identity(self):
        self.assertIsNone(self.updated())


class SamplingEvidenceTests(unittest.TestCase):
    def test_updated_file_is_recorded_as_reviewed_update(self):
        from ruinedfooocus.features.chat import sampling_sources

        with tempfile.TemporaryDirectory() as temp:
            model = Path(temp) / "Model-Q4_K_M.gguf"
            model.write_bytes(b"updated weights")
            row = MappingProxyType(
                {
                    "id": "existing:llm/Model-Q4_K_M.gguf",
                    "profile_id": "language:model",
                    "identity_evidence": "same_repository_filename_updated",
                    "artifact": MappingProxyType({"sha256": "b" * 64}),
                }
            )
            with mock.patch.object(sampling_sources, "updated_artifact", return_value=row):
                value = sampling_sources._refresh_sampling_source(
                    model, offline=True, cache_dir=temp
                )
                self.assertEqual(value["status"], "reviewed_update")
                self.assertEqual(value["profile_id"], "language:model")
                cached = sampling_sources.cached_sampling_source(model, cache_dir=temp)
                self.assertEqual(sampling_sources.reviewed_source_artifact(model, cached), row)
            with mock.patch.object(sampling_sources, "updated_artifact", return_value=None):
                self.assertEqual(sampling_sources.cached_sampling_source(model, cache_dir=temp), {})


class RepositoryFilesTests(unittest.TestCase):
    def test_parses_lfs_files_and_follows_renames(self):
        from ruinedfooocus.core import hub_download

        response = mock.Mock(url=f"https://huggingface.co/api/models/{REPO}")
        response.json.return_value = {
            "id": "publisher/Renamed-GGUF",
            "sha": NEW_COMMIT,
            "siblings": [
                {"rfilename": "README.md", "size": 10},
                {
                    "rfilename": "Model-Q4_K_M.gguf",
                    "size": 120,
                    "lfs": {"sha256": "b" * 64, "size": 120},
                },
            ],
        }
        session = mock.Mock()
        session.get.return_value = response
        with (
            mock.patch.object(hub_download, "get_session", return_value=session),
            mock.patch.object(hub_download, "_saved_token", return_value=None),
        ):
            result = hub_download.repository_files(REPO)
        self.assertEqual(result["repository"], "publisher/Renamed-GGUF")
        self.assertEqual(result["commit"], NEW_COMMIT)
        self.assertEqual(result["files"], {"Model-Q4_K_M.gguf": {"size": 120, "sha256": "b" * 64}})
        with self.assertRaises(ValueError):
            hub_download.repository_files("../etc")


class CatalogueTests(unittest.TestCase):
    def test_chat_rows_are_unique_and_link_to_huggingface(self):
        from ruinedfooocus.core.model_catalogue import catalogue_directory

        seen = {}
        for path in sorted(catalogue_directory().glob("llm*.json")):
            for key, info in json.loads(path.read_text(encoding="utf-8")).items():
                parsed = live_sources.parse_resolve_url(info["url"])
                self.assertIsNotNone(parsed, key)
                self.assertNotIn((parsed[0], parsed[2]), seen, key)
                seen[(parsed[0], parsed[2])] = key


if __name__ == "__main__":
    unittest.main()
