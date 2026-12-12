"""Native source update channels: target choice, verification and rollback."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from ruinedfooocus.packaging import native_channels as channels
from ruinedfooocus.packaging import native_sources as sources

COMFY = {"name": "ComfyUI", "path": "ComfyUI", "url": "u1", "hash": "a" * 40}
GGUF = {"name": "molbal/ComfyUI-GGUF", "path": "gguf", "url": "u2", "hash": "b" * 40}
REPOS = [COMFY, GGUF]


class ChannelChoiceTests(unittest.TestCase):
    def test_cli_then_environment_then_profile_then_default(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(channels.selected_channel(), "stable")
            self.assertEqual(
                channels.selected_channel(None, {channels.SETTING: "latest"}), "latest"
            )
            self.assertEqual(channels.selected_channel(None, {channels.SETTING: "bogus"}), "stable")
        with patch.dict("os.environ", {channels.ENVIRONMENT: "pinned"}):
            self.assertEqual(
                channels.selected_channel(None, {channels.SETTING: "latest"}), "pinned"
            )
            self.assertEqual(channels.selected_channel("latest", {}), "latest")

    def test_stable_tag_follows_each_publishers_numbering(self):
        tags = ["v0.9.10", "v0.48.2", "v0.48.10", "v0.48.2-rc1", "latest", "v1"]
        self.assertEqual(channels._stable_tag("ComfyUI", tags), "v0.48.10")
        self.assertEqual(
            channels._stable_tag("molbal/ComfyUI-GGUF", ["v26-12-09", "v26-01-30", "v25-12-31"]),
            "v26-12-09",
        )
        self.assertIsNone(channels._stable_tag("ComfyUI", ["nightly"]))
        self.assertIsNone(channels._stable_tag("other/repo", ["v1.0.0"]))

    def test_rejected_target_falls_back_to_last_working_then_pin(self):
        state = {
            "repos": {
                "ComfyUI": {"last_good": "c" * 40, "rejected": {"d" * 40: "broke"}},
                "molbal/ComfyUI-GGUF": {"rejected": {"e" * 40: "broke"}},
            }
        }
        wanted = {"ComfyUI": "d" * 40, "molbal/ComfyUI-GGUF": "e" * 40}
        targets = channels.plan(
            REPOS, "stable", state, lambda repo: channels.Target(wanted[repo["name"]], "v9")
        )
        self.assertEqual(targets["ComfyUI"].revision, "c" * 40)
        self.assertEqual(targets["molbal/ComfyUI-GGUF"].revision, GGUF["hash"])
        self.assertIn("rejected", targets["ComfyUI"].label)

    def test_record_keeps_good_and_rejected_revisions_and_due_interval(self):
        targets = {"ComfyUI": channels.Target("f" * 40, "v1.0.0")}
        good = channels.record({}, "stable", targets, ok=True, now=100)
        self.assertEqual(good["repos"]["ComfyUI"]["last_good"], "f" * 40)
        bad = channels.record(
            good, "stable", {"ComfyUI": channels.Target("9" * 40, "v2")}, ok=False, reason="x"
        )
        self.assertEqual(bad["repos"]["ComfyUI"]["last_good"], "f" * 40)
        self.assertEqual(bad["repos"]["ComfyUI"]["rejected"], {"9" * 40: "x"})
        self.assertFalse(
            channels.due(good, "stable", now=100 + channels.CHECK_INTERVAL_SECONDS - 1)
        )
        self.assertTrue(channels.due(good, "stable", now=100 + channels.CHECK_INTERVAL_SECONDS))
        self.assertTrue(channels.due(good, "latest", now=101))
        self.assertEqual(channels.active_revisions(REPOS, good)["ComfyUI"], "f" * 40)
        self.assertEqual(
            channels.active_revisions(REPOS, good)["molbal/ComfyUI-GGUF"], GGUF["hash"]
        )


class GitResolutionTests(unittest.TestCase):
    def test_tags_and_default_branch_of_a_real_repository(self):
        import pygit2

        with tempfile.TemporaryDirectory() as folder:
            repository = pygit2.init_repository(folder)
            signature = pygit2.Signature("t", "t@example.invalid")

            def commit(message, parents):
                tree = repository.TreeBuilder().write()
                return repository.create_commit(None, signature, signature, message, tree, parents)

            first = commit("one", [])
            second = commit("two", [first])
            third = commit("three", [second])
            repository.references.create("refs/remotes/origin/master", third)
            repository.references.create("refs/tags/v0.1.0", first)
            repository.references.create("refs/tags/v0.2.0", second)
            repository.free()
            repo = dict(COMFY, hash=str(first))
            self.assertEqual(
                channels.resolve_target(repo, "stable", folder),
                channels.Target(str(second), "v0.2.0"),
            )
            self.assertEqual(channels.resolve_target(repo, "latest", folder).revision, str(third))
            self.assertEqual(channels.resolve_target(repo, "pinned", folder).revision, str(first))


class UpdateFlowTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.state = Path(self.folder.name) / "state.json"
        patches = [
            patch.object(channels, "state_path", return_value=self.state),
            patch.object(sources, "_profile", return_value={}),
            patch.object(sources, "_publish"),
            patch.object(
                sources, "_repo_dir", side_effect=lambda repo: Path(self.folder.name) / repo["path"]
            ),
            patch.object(sources, "_head", return_value=None),
            patch.dict("os.environ", {}, clear=False),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        for repo in REPOS:
            (Path(self.folder.name) / repo["path"]).mkdir()
        sources._pending.clear()
        sources._active.clear()
        self.addCleanup(sources._pending.clear)
        self.addCleanup(sources._active.clear)

    def run_update(self, channel, resolved):
        clone = Mock(return_value=True)
        with patch.object(
            channels, "resolve_target", side_effect=lambda repo, ch, path: resolved[repo["name"]]
        ):
            active = sources.update_sources(
                REPOS, cli_channel=channel, git_clone=clone, fetch=Mock()
            )
        return active, clone

    def test_pinned_checks_out_tested_revisions_without_verification(self):
        active, clone = self.run_update("pinned", {})
        self.assertEqual(active, {"ComfyUI": COMFY["hash"], "molbal/ComfyUI-GGUF": GGUF["hash"]})
        self.assertFalse(sources._pending)
        self.assertEqual(channels.read_state(self.state)["channel"], "pinned")

    def test_new_release_is_checked_out_then_verified_or_rolled_back(self):
        resolved = {
            "ComfyUI": channels.Target("1" * 40, "v0.49.0"),
            "molbal/ComfyUI-GGUF": channels.Target(GGUF["hash"], "v26-12-09"),
        }
        active, clone = self.run_update("stable", resolved)
        self.assertEqual(active["ComfyUI"], "1" * 40)
        self.assertTrue(sources._pending)

        restore = Mock(return_value=True)
        kept = sources.verify_sources(REPOS, ".", git_clone=restore, checks=[lambda: (True, None)])
        self.assertTrue(kept)
        self.assertEqual(channels.read_state(self.state)["repos"]["ComfyUI"]["last_good"], "1" * 40)
        restore.assert_not_called()

        resolved["ComfyUI"] = channels.Target("2" * 40, "v0.50.0")
        self.state.write_text(self.state.read_text().replace('"checked_at"', '"old_checked_at"'))
        self.run_update("stable", resolved)
        rolled = sources.verify_sources(
            REPOS,
            ".",
            git_clone=restore,
            checks=[lambda: (False, "required native schemas changed")],
        )
        self.assertFalse(rolled)
        state = channels.read_state(self.state)
        self.assertIn("2" * 40, state["repos"]["ComfyUI"]["rejected"])
        self.assertEqual(sources._active["ComfyUI"], "1" * 40)
        restore.assert_any_call(
            "u1", str(Path(self.folder.name) / "ComfyUI"), "ComfyUI", hash="1" * 40
        )

        # The rejected release is not tried again on the next check.
        self.state.write_text(self.state.read_text().replace('"checked_at"', '"old_checked_at"'))
        active, _ = self.run_update("stable", resolved)
        self.assertEqual(active["ComfyUI"], "1" * 40)
        self.assertFalse(sources._pending)

    def test_offline_keeps_the_checkout(self):
        clone = Mock()
        active = sources.update_sources(REPOS, offline=True, git_clone=clone)
        clone.assert_not_called()
        self.assertEqual(active["ComfyUI"], COMFY["hash"])


class PackagePlanDeferralTests(unittest.TestCase):
    def test_core_exact_pins_win_over_overlay_pins(self):
        from ruinedfooocus.packaging.package_plan import PackageLayer, defer_to_core

        base = PackageLayer(
            "core", ("comfy-kitchen==0.3.0", "transformers>=4.50"), "s", "r", "l", "d"
        )
        overlay = PackageLayer(
            "rf",
            ("comfy_kitchen==0.2.43", "transformers<=5.27", "einops==0.8.2"),
            "s",
            "r",
            "l",
            "d",
        )
        self.assertEqual(
            defer_to_core(base, overlay).requirements, ("transformers<=5.27", "einops==0.8.2")
        )
        unchanged = PackageLayer("rf", ("einops==0.8.2",), "s", "r", "l", "d")
        self.assertIs(defer_to_core(base, unchanged), unchanged)


class SnapshotRevisionTests(unittest.TestCase):
    def test_active_revisions_select_the_generated_snapshot(self):
        from ruinedfooocus.features.models import native_snapshot as snapshot

        self.addCleanup(
            snapshot.use_revisions,
            snapshot.ACCEPTED_COMFY_PIN,
            snapshot.ACCEPTED_GGUF_PIN,
            snapshot.DEFAULT_SNAPSHOT,
        )
        snapshot.use_revisions("1" * 40, "2" * 40, Path("generated.json"))
        self.assertEqual(snapshot._default_path(), Path("generated.json"))
        self.assertEqual(snapshot._pins_for(Path("generated.json")), ("1" * 40, "2" * 40))
        self.assertEqual(
            snapshot._pins_for(snapshot.DEFAULT_SNAPSHOT),
            (snapshot.ACCEPTED_COMFY_PIN, snapshot.ACCEPTED_GGUF_PIN),
        )
        snapshot.use_revisions(
            snapshot.ACCEPTED_COMFY_PIN, snapshot.ACCEPTED_GGUF_PIN, snapshot.DEFAULT_SNAPSHOT
        )
        self.assertEqual(snapshot._default_path(), snapshot.DEFAULT_SNAPSHOT)


class LlamaChannelTests(unittest.TestCase):
    def test_llama_cpp_follows_the_native_channel(self):
        from ruinedfooocus.backends.llama import llama_update
        import ruinedfooocus.app.state as shared

        for value, expected in (
            ("pinned", False),
            ("stable", True),
            ("latest", True),
            (None, True),
        ):
            with (
                patch.dict("os.environ", {}, clear=False),
                patch.object(
                    shared,
                    "settings",
                    Mock(default_settings={channels.SETTING: value} if value else {}),
                ),
            ):
                self.assertEqual(llama_update.automatic_update_enabled(), expected, value)

    def test_stable_channel_maps_the_release_commit_to_its_numbered_build(self):
        from ruinedfooocus.backends.llama import llama_update

        responses = {
            f"{llama_update._RELEASES}/latest": {"tag_name": "v1.1.1"},
            "https://api.github.com/repos/ggml-org/llama.cpp/commits/v1.1.1": {"sha": "c" * 40},
            f"{llama_update._RELEASES}/tags/b12977": {"tag_name": "b12977"},
        }

        def get(url, check_cancelled, *, params=None, limit=None):
            if url.endswith("/tags"):
                return (
                    [
                        {"name": "b13000", "commit": {"sha": "d" * 40}},
                        {"name": "b12977", "commit": {"sha": "c" * 40}},
                    ]
                    if params["page"] == 1
                    else []
                )
            return responses[url]

        with patch.object(llama_update, "_get_json", side_effect=get):
            self.assertEqual(llama_update._stable_release(None), {"tag_name": "b12977"})


if __name__ == "__main__":
    unittest.main()
