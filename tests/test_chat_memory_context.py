"""Chat memories (read, add, update, delete; on compaction too) and the context meter."""

import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.features.chat import context_usage, memories


class MemoryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        patcher = patch.object(
            memories,
            "folder",
            side_effect=lambda scope=None: self.root / memories._scope_name(scope),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_notes_are_markdown_files_with_an_index(self):
        row = memories.add("Name is Ivan", details="Prefers Ukrainian.")
        note = (self.root / "general" / f"{row['id']}.md").read_text(encoding="utf-8")
        self.assertIn("description: Name is Ivan", note)
        self.assertIn("Prefers Ukrainian.", note)
        index = (self.root / "general" / "MEMORY.md").read_text(encoding="utf-8")
        self.assertIn(f"[{row['id']}]({row['id']}.md) - Name is Ivan", index)
        # The prompt carries the index line only; "+" says details can be read.
        self.assertIn(f"- [{row['id']}] Name is Ivan +", memories.prompt_block())
        self.assertIn("## User", index)
        self.assertNotIn("Ukrainian", memories.prompt_block())

    def test_a_note_written_by_hand_is_read(self):
        (self.root / "general").mkdir(parents=True)
        (self.root / "general" / "hand-note.md").write_text(
            # With the mark some editors put at the start of a file.
            "---\ndescription: Works on RuinedFooocus\n---\nDetails.\n",
            encoding="utf-8-sig",
        )
        self.assertEqual(memories.find("hand-note")["text"], "Works on RuinedFooocus")

    CLAUDE_NOTE = (
        '---\nname: release-steps\ndescription: "Public release: nine files"\n'
        "metadata:\n  type: project\n  tags: [a, b]\n---\n\n"
        "**Files:** a public release has to have 9 assets.\n\n- Card: RX 7900 XTX.\n"
    )

    def test_memory_files_of_another_program_work_as_they_are(self):
        saved, refused = memories.import_files(
            [
                ("release-steps.md", self.CLAUDE_NOTE),
                ("how to answer.md", "---\ndescription: Short answers\ntype: feedback\n---\nWhy."),
                ("CLAUDE.md", "# Project rules\n\nRun the tests before a push.\n"),
                ("Мои заметки.txt", "Кошку зовут Бисквит"),
                ("MEMORY.md", "# Notes\n- [Release](release-steps.md)"),
                ("empty.md", "  \n"),
            ]
        )
        self.assertEqual(len(saved), 4)
        self.assertEqual(refused, {"MEMORY.md": "index", "empty.md": "empty"})
        rows = {row["text"]: row for row in memories.load()}
        self.assertEqual(
            {text: row["category"] for text, row in rows.items()},
            {
                "Public release: nine files": "project",
                "Short answers": "preference",
                "Project rules": "reference",  # A page to look up, not a fact about the user.
                "Кошку зовут Бисквит": "user",
            },
        )
        for row in rows.values():  # Whatever the file is called, its id finds it.
            self.assertEqual(memories.find(row["id"])["path"], row["path"])
        self.assertEqual(
            memories.import_files([("release-steps.md", self.CLAUDE_NOTE)])[1],
            {"release-steps.md": "same"},
        )
        self.assertEqual(
            memories.import_files([("release-steps.md", "Another one")])[0], ["release-steps.md"]
        )
        self.assertEqual(memories.find("release-steps")["text"], "Public release: nine files")

    def test_an_edited_foreign_note_keeps_its_file_and_its_other_lines(self):
        memories.import_files([("My Notes.md", self.CLAUDE_NOTE)])
        row = memories.load()[0]
        self.assertTrue(memories.update(row["id"], "Public release: ten files"))
        text = (self.root / "general" / "My Notes.md").read_text(encoding="utf-8")
        for kept in ("name: release-steps", "  tags: [a, b]", "RX 7900 XTX", "ten files"):
            self.assertIn(kept, text)
        self.assertEqual(memories.load()[0]["category"], "project")
        self.assertTrue(memories.delete(row["id"]))
        self.assertEqual(memories.load(), [])

    def test_the_index_of_another_program_is_not_overwritten(self):
        base = self.root / "general"
        base.mkdir(parents=True)
        (base / "MEMORY.md").write_text("# My own list\n- a\n", encoding="utf-8")
        memories.add("Name is Ivan")
        memories.add("Likes foxes")
        self.assertEqual(
            (base / "MEMORY-original.md").read_text(encoding="utf-8"), "# My own list\n- a\n"
        )
        self.assertEqual(len(memories.load()), 2)

    def test_passages_that_fit_the_message_are_found_and_no_others(self):
        memories.import_files(
            [
                ("release-steps.md", self.CLAUDE_NOTE),
                ("house.md", "# House rules\n\nBins go out on Thursday.\nNo shoes inside.\n"),
                ("photos.md", "# Holiday\n\nThe photos are on the blue disk.\n"),
            ]
        )
        for message, answer in (
            ("How many assets does a public release have?", "9 assets"),
            ("When do the bins go out?", "Thursday"),
        ):
            found = memories.recall(message)
            self.assertIn(answer, found)
            self.assertNotIn("blue disk", found)
        for message in ("Explain how photosynthesis works", "What is 2+2?", "Hello!", ""):
            self.assertEqual(memories.recall(message), "", message)
        self.assertLess(len(memories.recall("bins Thursday shoes " * 20, context=4096)), 1200)
        # English notes: a question in another language is translated for the lookup.
        self.assertTrue(memories.needs_translation("Когда выносить мусор?"))
        self.assertTrue(memories.needs_translation("Wann wird der Müll abgeholt und wohin?"))
        self.assertFalse(memories.needs_translation("When is the trash collected?"))

    def test_the_passages_go_with_the_message_not_into_the_system_prompt(self):
        import ruinedfooocus.app.resource_lifecycle  # noqa: F401  The stand-ins sit beside it.
        from tests.test_chat_turns import pipeline_module

        memories.import_files([("house.md", "# House rules\n\nBins go out on Thursday.\nMore.")])
        chat = pipeline_module().pipeline()
        asked = []

        def translate(request):
            asked.append(request["messages"][0]["content"])
            return {"choices": [{"message": {"content": "When do the bins go out?"}}]}

        chat.llm = SimpleNamespace(
            runtime_snapshot={"effective": {"context": 4096}}, handle_chat_completions=translate
        )
        for question, translations in (("When do the bins go out?", 0), ("Когда мусор?", 1)):
            turn = [{"role": "system", "content": "S"}, {"role": "user", "content": question}]
            chat._recall(turn, question, None)
            self.assertEqual(turn[0]["content"], "S")
            self.assertIn("Thursday", turn[1]["content"])
            self.assertTrue(turn[1]["content"].endswith(question))
            self.assertEqual(len(asked), translations)

    def test_arguments_that_are_no_object_change_nothing(self):
        self.assertEqual(memories.apply("[1]"), ("", None))
        self.assertEqual(memories.load(), [])

    def test_the_model_reads_adds_updates_and_deletes_by_id(self):
        shown, note = memories.apply(
            {"action": "add", "text": "Likes foxes", "details": "Red ones."}
        )
        self.assertIn("Remembered", shown)
        self.assertIsNone(note)
        self.assertIn("Already", memories.apply({"action": "add", "text": "likes foxes"})[0])
        row = memories.load()[0]
        shown, note = memories.apply(json.dumps({"action": "read", "id": row["id"]}))
        self.assertEqual(shown, "")
        self.assertIn("Red ones.", note)
        self.assertIn("Red ones.", memories.apply({"action": "search", "query": "foxes"})[1])
        self.assertIn(
            "updated",
            memories.apply({"action": "update", "id": f"[{row['id']}]", "text": "Likes cats"})[0],
        )
        self.assertEqual(memories.load()[0]["text"], "Likes cats")
        self.assertIn("Forgot", memories.apply({"action": "delete", "id": row["id"]})[0])
        self.assertEqual(memories.load(), [])
        self.assertIn("already forgotten", memories.apply({"action": "delete", "id": "zzzz"})[0])

    def test_each_assistant_keeps_its_own_notes(self):
        memories.add("Shared fact", scope="Coder")
        self.assertEqual(memories.load(), [])
        self.assertEqual(len(memories.load("Coder")), 1)

    def test_a_deleted_assistant_leaves_no_notes(self):
        memories.add("Likes tea", scope="user:abc")
        memories.add("Name is Ivan")
        memories.forget_assistant("user:abc")
        memories.forget_assistant("__normal__")
        self.assertFalse((self.root / "user-abc").exists())
        self.assertTrue((self.root / "general").exists())

    def test_compaction_adds_updates_and_deletes(self):
        keep = memories.add("Likes anime")
        old = memories.add("Uses SDXL")
        changed = memories.apply_compaction(
            ["Lives in Kyiv", f"UPDATE {old['id']}: Uses Anima now", f"DELETE {keep['id']}"]
        )
        self.assertEqual(changed, 3)
        self.assertEqual(
            sorted(row["text"] for row in memories.load()), ["Lives in Kyiv", "Uses Anima now"]
        )

    def test_a_listed_note_repeated_by_the_model_is_not_saved_again(self):
        note = memories.add("Works as a maritime analyst")
        for _ in range(3):
            memories.apply_compaction([f"[{note['id']}]: Works as a maritime analyst"])
        self.assertEqual([row["text"] for row in memories.load()], ["Works as a maritime analyst"])
        memories.apply_compaction([f"[{note['id']}]: Works as a nurse in Lviv"])
        self.assertEqual([row["text"] for row in memories.load()], ["Works as a nurse in Lviv"])

    def test_reworded_duplicates_are_not_saved_and_forget_needs_no_id(self):
        memories.add("Name: Ivan.")
        self.assertIsNone(memories.add("name: ivan"))
        memories.add("Prefers short answers", category="preference")
        memories.add("RuinedFooocus development guide", category="reference")
        shown, _ = memories.apply({"action": "forget", "query": "short answers"})
        self.assertIn("Forgot: Prefers short answers", shown)
        # A vague second call deletes nothing.
        self.assertIn("Nothing", memories.apply({"action": "forget", "query": "answers guide"})[0])
        memories.delete(memories.find("ruinedfooocus-development")["id"])
        self.assertEqual([row["text"] for row in memories.load()], ["Name: Ivan."])
        row = memories.load()[0]
        self.assertIn("Forgot", memories.apply({"action": "forget", "id": row["id"]})[0])

    def test_project_notes_load_only_as_titles_and_are_searched(self):
        memories.add("Name is Ivan", category="user")
        memories.add("Prefers short answers", category="preference")
        project = memories.add(
            "Builds RuinedFooocus", category="project", details="Tauri app, ComfyUI backend."
        )
        block = memories.prompt_block()
        self.assertIn("Name is Ivan", block)
        self.assertIn(f"[{project['id']}] (project) Builds RuinedFooocus", block)
        self.assertNotIn("Tauri app", block)
        found = memories.apply({"action": "search", "query": "comfyui backend"})[1]
        self.assertIn("Tauri app", found)

    def test_several_notes_in_one_add_and_unchanged_updates_say_so(self):
        shown, _ = memories.apply(
            {
                "action": "add",
                "notes": [
                    {"text": "Name is Ivan", "category": "user"},
                    {"text": "Prefers short answers", "category": "preference"},
                    {"text": "Builds RuinedFooocus", "category": "project"},
                ],
            }
        )
        self.assertEqual(shown.count("Remembered"), 3)
        row = memories.find(memories.load()[0]["id"])
        self.assertIn(
            "unchanged",
            memories.apply({"action": "update", "id": row["id"], "text": row["text"]})[0],
        )

    def test_a_long_note_is_read_as_digest_headings_and_matching_passages(self):
        sections = [f"## Part {i}\n" + (f"topic{i} " * 300) for i in range(12)]
        row = memories.add("Big spec", category="reference", details="\n\n".join(sections))
        row = memories.find(row["id"])
        self.assertTrue(memories.needs_digest(row, 4096))
        calls = []

        def summarize(piece, limit):
            calls.append(len(piece))
            return piece.split("\n")[0] + " summary"

        memories.make_digest(row, summarize, 4096)
        self.assertGreater(len(calls), 1)  # Every piece was condensed.
        self.assertFalse(memories.needs_digest(row, 4096))
        view = memories.read_view(row, "topic7", 4096)
        self.assertIn("Digest of the whole note", view)
        self.assertIn("Part 0 summary", view)
        self.assertIn("Sections: Part 0", view)
        self.assertIn("topic7", view)
        self.assertLessEqual(len(view), memories.read_size(4096) + 400)
        # A changed note needs a new digest, and the digest of the old text goes.
        memories.update(row["id"], details=row["details"] + " more")
        self.assertTrue(memories.needs_digest(memories.find(row["id"]), 4096))
        self.assertEqual(self.digests(), [])

    def digests(self):
        return [path.name for path in (self.root / "general").glob(".*.digest.md")]

    def test_a_forgotten_note_leaves_no_digest(self):
        kept = memories.add("Kept", details="kept " * 2000, category="reference")
        gone = memories.add("Private", details="private " * 2000, category="reference")
        for row in (kept, gone):
            memories.save_digest(row, "what it says")
        memories.delete(gone["id"])
        self.assertEqual(self.digests(), [f".{kept['id']}.digest.md"])
        memories.update(kept["id"], text="Kept, renamed", details=kept["details"])
        self.assertEqual(len(self.digests()), 1)  # The same text: its digest still holds.

    def test_an_overfull_memory_asks_compaction_to_merge(self):
        for index in range(40):
            memories.add(f"user fact {index} " + "z" * 60)
        self.assertTrue(memories.over_budget(context=4096))
        request = context_usage.memory_request("", 4096, consolidate=True)
        self.assertIn("merge related", request["messages"][1]["content"])

    def test_a_small_context_gets_a_smaller_memory_budget(self):
        for index in range(30):
            memories.add(f"project fact {index} " + "y" * 60, category="project")
        small = memories.prompt_block(context=4096)
        large = memories.prompt_block(context=32768)
        self.assertLess(len(small), len(large))
        self.assertLessEqual(len(small), memories.budget(4096) + 200)
        self.assertIn("more: search for them", small)

    def test_compaction_files_notes_by_category(self):
        memories.apply_compaction(
            ["[project]: Ships version 2 in May", "Likes cats", "preference: Answers in Ukrainian"]
        )
        categories = {row["text"]: row["category"] for row in memories.load()}
        self.assertEqual(
            categories,
            {
                "Ships version 2 in May": "project",
                "Likes cats": "user",
                "Answers in Ukrainian": "preference",
            },
        )
        # General chat is one folder, from the page or the API.
        self.assertEqual(memories._scope_name("__normal__"), memories._scope_name(None))

    def test_the_index_keeps_the_newest_within_its_budget(self):
        for index in range(40):
            row = memories.add(f"fact number {index} " + "x" * 80)
            note = self.root / "general" / f"{row['id']}.md"
            note.write_text(
                note.read_text(encoding="utf-8").replace("created: ", f"created: {index:03d}"),
                encoding="utf-8",
            )
        block = memories.prompt_block()
        self.assertLessEqual(len(block), memories.MAX_PROMPT_CHARS + 200)  # With its header.
        self.assertIn("fact number 39", block)
        self.assertNotIn("fact number 0 ", block)


class ContextTests(unittest.TestCase):
    def test_usage_counts_parts_and_leaves_the_rest_to_messages(self):
        client = SimpleNamespace(
            count_tokens=lambda text: len(text.split()),
            runtime_snapshot={"effective": {"context": 4096}},
        )
        report = context_usage.usage(
            client, 1000, 900, {"system": "a b c", "memories": "d e", "summary": ""}, reply=100
        )
        self.assertEqual(report["context"], 4096)
        self.assertEqual(report["parts"], {"system": 3, "memories": 2, "messages": 995})
        self.assertEqual(report["free"], 2996)

    def test_compaction_parses_memory_lines_and_strips_thinking(self):
        summary, found = context_usage.parse_compaction(
            "<think>x</think>They talked about foxes.\nMEMORY: Likes foxes\n"
            "MEMORY UPDATE ab12cd: Lives in Lviv\nMEMORY DELETE ef34gh"
        )
        self.assertEqual(summary, "They talked about foxes.")
        self.assertEqual(found, ["Likes foxes", "UPDATE ab12cd: Lives in Lviv", "DELETE ef34gh"])

    def test_a_chat_longer_than_the_context_is_summarized_in_parts(self):
        import ruinedfooocus.app.resource_lifecycle  # noqa: F401  The stand-ins sit beside it.
        from tests.test_chat_turns import pipeline_module

        asked = []

        def answer(request):
            content = request["messages"][1]["content"]
            asked.append(len(content))
            facts = sorted(set(re.findall(r"fact\d+", content)))
            return {"choices": [{"message": {"content": " ".join(facts) + " MEMO" * 20}}]}

        module = pipeline_module()
        chat = module.pipeline()
        chat.llm = SimpleNamespace(
            count_tokens=len,  # A character is a token, as in Chinese.
            runtime_snapshot={"effective": {"context": 4096}},
            handle_chat_completions=answer,
        )
        history = [{"role": "user", "content": f"fact{index} " + "字" * 900} for index in range(12)]
        with patch.object(module.worker, "check_interrupt", create=True):
            summary = chat._compact({}, history)
        self.assertGreater(len(asked), 3)
        self.assertLess(max(asked), 4096)
        self.assertEqual(set(re.findall(r"fact\d+", summary)), {f"fact{i}" for i in range(12)})
        self.assertLessEqual(len(summary), 4096 // 6)

    def test_a_lone_closing_think_tag_is_dropped(self):
        summary, _ = context_usage.parse_compaction("reasoning here</think>The summary.")
        self.assertEqual(summary, "The summary.")

    def test_a_4k_context_request_fits(self):
        history = [
            {"role": "user", "content": "word " * 4000},
            {"role": "assistant", "content": "ok"},
        ]
        text = context_usage.transcript(history)
        for per_token in (4, 1):  # English, Chinese
            count = lambda text, per_token=per_token: len(text) // per_token
            notes = "- [ab12cd] Likes foxes"
            frame = context_usage.memory_request("", 4096, notes)
            room = context_usage.compaction_room(frame, 4096, count)
            parts = context_usage.compaction_parts(text, room, count)
            self.assertEqual("".join(parts), text)
            for part in parts:
                request = context_usage.memory_request(part, 4096, notes)
                used = sum(count(message["content"]) for message in request["messages"])
                self.assertLess(used + request["max_tokens"], 4096)
        text = request["messages"][1]["content"]
        self.assertIn("[ab12cd]", text)
        self.assertIn("MEMORY UPDATE", text)

    def test_the_summary_and_memories_go_into_one_system_prompt(self):
        from ruinedfooocus.server.routes import chat

        payload = SimpleNamespace(memory=True, assistant=None)
        with patch.object(memories, "prompt_block", return_value="MEM"):
            messages, parts = chat._with_memory_and_summary(
                [
                    {"role": "system", "content": "Be kind."},
                    {"role": "assistant", "content": "Earlier: foxes.", "summary": True},
                    {"role": "user", "content": "hi"},
                ],
                payload,
            )
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertIn("Be kind.", messages[0]["content"])
        self.assertIn("MEM", messages[0]["content"])
        self.assertIn("Earlier: foxes.", messages[0]["content"])
        self.assertEqual(parts["summary"], "Earlier: foxes.")
        cleaned, _ = chat._with_memory_and_summary(
            [
                {"role": "user", "content": "remember me"},
                {
                    "role": "assistant",
                    "content": "Saved.\n\n*Remembered: Name is Ivan.*\n\n*Already remembered: x*",
                },
            ],
            SimpleNamespace(memory=False, assistant=None),
        )
        self.assertEqual(cleaned[-1]["content"], "Saved.")
        self.assertNotIn("summary", messages[1])


if __name__ == "__main__":
    unittest.main()


class SmallModelTests(unittest.TestCase):
    def test_a_bundled_note_becomes_one_note_per_fact(self):
        facts = memories.split_facts(
            "Name: Ivan. Preference: short answers. Building RuinedFooocus, a Tauri app.", "user"
        )
        self.assertEqual([category for _, category in facts], ["user", "preference", "project"])
        self.assertEqual(memories.split_facts("Name is Ivan.", "user"), [("Name is Ivan.", "user")])
        self.assertEqual(
            memories.split_facts("Name: Ivan Preference: short answers", "user"),
            [("Name: Ivan.", "user"), ("Preference: short answers", "preference")],
        )
        self.assertEqual(
            memories.split_facts("Name: Ivan. Preference: short", "user")[0],
            ("Name: Ivan.", "user"),
        )
        self.assertEqual(
            memories.split_facts("Project: RuinedFooocus app", "user"),
            [("Project: RuinedFooocus app", "project")],
        )

    def test_asking_to_remember_or_forget_is_recognized_in_several_languages(self):
        for text in (
            "Please remember this",
            "Forget that I like cats",
            "Запомни: я Ваня",
            "Забудь это",
            "Запам'ятай мене",
            "記住我的名字",
        ):
            self.assertIsNotNone(memories.change_request(text), text)
        self.assertIsNone(memories.change_request("Why is the sky blue?"))


class LoopTests(unittest.TestCase):
    def test_a_looping_reply_is_cut_where_it_began(self):
        emoji = (
            "Good news, Ivan. "
            + "🦞🤝💕🧿✨🌻🌈🤍🐊👅💀🔥💉💜🖤👻🦴🕷🍄🩸🫀🫦🔥🤤🪬🔮🫂🎀🧸🦋🪼🐍🧪💊💊🖤🦴💀🎀👀🧠"
        )
        self.assertEqual(emoji[: context_usage.loop_start(emoji)].strip(), "Good news, Ivan.")
        repeated = "Hello there. " + "I am going to stop now and say it again! " * 4
        self.assertEqual(
            repeated[: context_usage.loop_start(repeated)].strip(),
            "Hello there. I am going to stop now and say it again!",
        )

    def test_ordinary_replies_are_not_cut(self):
        table = "| a | b |\n|---|---|\n" + "".join(f"| row {k} | value {k} |\n" for k in range(30))
        self.assertIsNone(context_usage.loop_start(table))
        # Thoughts may come back to a draft or draw a line; only a loop stops them.
        draft = "An old silent pond, a frog jumps into the pond, splash! Silence again.\n"
        thoughts = "".join(f"Draft {n}, a little different in tone:\n{draft}" for n in range(9))
        for text in (thoughts, "I compare the rows. " * 3 + "-" * 200, "x" * 899):
            self.assertFalse(context_usage.only_repeats(text))
        for text in (draft * 20, "First I think. " + "Wait, no. " * 100):
            self.assertTrue(context_usage.only_repeats(text))
        # Rules, table borders and boxes, written character by character.
        border = "+" + "-" * 30 + "+" + "-" * 30 + "+\n"
        box = (
            "\u250c"
            + "\u2500" * 70
            + "\u2510\n\u2502 Plan \u2502\n\u2514"
            + "\u2500" * 70
            + "\u2518\n"
        )
        for drawn in (
            "Title\n" + "-" * 78 + "\nText\n" + "=" * 78 + "\n",
            "\n".join(["| Name | " + "x" * 60 + " |", "|" + "-" * 70 + "|" + "-" * 62 + "|"]),
            border.join(["", *(f"| row {n} | value |\n" for n in range(6)), ""]),
            "".join(box.replace("Plan", name) for name in ("Plan", "Build", "Check")),
            "* " * 40 + "\n" + "." * 90 + " 12\n" + "." * 90 + " 13\n",
        ):
            for end in range(1, len(drawn) + 1):
                self.assertIsNone(context_usage.loop_start(drawn[:end]), drawn[:end][-80:])
        endless = "Here is the table.\n" + "-" * 900
        self.assertLess(context_usage.loop_start(endless), 40)
        self.assertIsNone(context_usage.loop_start("A normal reply, with code x = [a, b]. " * 2))


class ProjectorFitTests(unittest.TestCase):
    def test_a_projector_named_for_another_model_is_not_used(self):
        from ruinedfooocus.features.chat.llama_vision import projector_fits

        qwen = "mmproj-Qwen4-35B-A3B-F16.gguf"
        self.assertFalse(projector_fits(qwen, "LFM3-1.7B-Uncensored-AD-Q4_K_M.gguf"))
        self.assertTrue(projector_fits(qwen, "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"))
        self.assertTrue(projector_fits("mmproj-F16.gguf", "LFM3-1.7B.gguf"))
        self.assertTrue(
            projector_fits(
                "mmproj-Qwen3.8-27B-F16.gguf", "Huihui-Qwen3.8-27B-abliterated-Q4_K_M.gguf"
            )
        )


class LooseMemoryIdTests(unittest.TestCase):
    setUp = MemoryTests.setUp

    def test_a_made_up_id_deletes_the_note_it_clearly_means(self):
        memories.apply({"action": "add", "text": "Name: Ivan. Preference: likes cozy anime art"})
        line, _ = memories.apply({"action": "delete", "id": "cozy-anime-art"})
        self.assertIn("Forgot", line)
        self.assertEqual([row["text"] for row in memories.load()], ["Name: Ivan."])
        line, _ = memories.apply({"action": "delete", "id": "cozy-anime-art"})
        self.assertIn("already forgotten", line)
        self.assertEqual(len(memories.load()), 1)

    def test_what_a_message_asks_of_memory(self):
        for text in (
            "What do you remember about me?",
            "Do you still remember my name?",
            "I can't remember the name of that film",
            "Remember when we drew a fox?",
            "Forget it.",
            "Remove the hat from the picture",
            "Что ты обо мне помнишь?",
        ):
            self.assertIsNone(memories.change_request(text), text)
        for text, kind in (
            ("Please remember that I like foxes.", "remember"),
            ("Don't forget my name is Ivan", "remember"),
            ("Не забудь, меня зовут Иван", "remember"),
            ("Vergiss nicht, ich heiße Ivan", "remember"),
            ("Forget that I like anime.", "forget"),
            ("Draw a fox and forget that I like anime", "forget"),
            ("Забудь, что я люблю аниме", "forget"),
            ("Delete the note about anime", "forget"),
        ):
            self.assertEqual(memories.change_request(text)[0], kind, text)

    def test_different_matching_notes_are_kept_and_named(self):
        memories.add("Likes anime music")
        memories.add("Builds an anime game", category="project")
        line, _ = memories.apply({"action": "forget", "query": "anime"})
        self.assertIn("Several notes match", line)
        self.assertEqual(len(memories.load()), 2)

    def test_a_forget_in_another_language_gets_the_notes_to_pick_from(self):
        row = memories.add("Likes cozy anime")
        line, note = memories.apply({"action": "forget", "query": "аниме"})
        self.assertIn("Nothing like that", line)
        self.assertIn(row["id"], note)
        self.assertIn("Forgot", memories.apply({"action": "forget", "id": row["id"]})[0])

    def test_only_the_same_fact_is_a_duplicate(self):
        memories.add("Prefers cozy anime art")
        self.assertIsNone(memories.add("likes the cozy anime art"))
        for text in ("Never likes cozy anime art", "Uses port 7889", "Uses port 7890"):
            self.assertIsNotNone(memories.add(text), text)

    def test_category_labels_and_bare_category_names(self):
        memories.apply({"action": "add", "text": "user: Ivan", "category": "user"})
        memories.apply({"action": "add", "text": "preference: cozy anime art"})
        memories.apply({"action": "add", "notes": [{"text": "user"}, {"text": "preference"}]})
        memories.apply({"action": "add", "notes": [{"text": "project = RuinedFooocus"}]})
        memories.apply({"action": "add", "notes": [{"text": "reference", "details": "docs/x.md"}]})
        memories.apply({"action": "add", "notes": [{"text": "user Ivan"}]})
        rows = {row["text"]: row["category"] for row in memories.load()}
        self.assertEqual(
            rows,
            {
                "Ivan": "user",
                "cozy anime art": "preference",
                "RuinedFooocus": "project",
                "docs/x.md": "reference",
            },
        )

    def test_a_delete_the_user_did_not_ask_for_is_refused(self):
        memories.apply({"action": "add", "text": "Name: Ivan. Preference: likes cozy anime art"})
        request = "Forget that I like anime."
        ivan = next(row for row in memories.load() if "Ivan" in row["text"])
        memories.apply({"action": "forget", "query": "anime"}, request=request)
        line, _ = memories.apply({"action": "delete", "id": ivan["id"]}, request=request)
        self.assertIn("Kept", line)
        self.assertEqual([row["text"] for row in memories.load()], ["Name: Ivan."])
        memories.apply({"action": "delete", "id": ivan["id"]}, request="Forget everything.")
        self.assertEqual(memories.load(), [])

    def test_stray_action_characters_and_an_id_in_query(self):
        memories.apply({"action": "add", "text": "Name: Ivan. Preference: likes cozy anime art"})
        anime = next(row for row in memories.load() if "anime" in row["text"])
        line, _ = memories.apply(
            {"action": "forget>", "query": anime["id"]}, request="Forget that I like anime."
        )
        self.assertIn("Forgot", line)
        self.assertEqual([row["text"] for row in memories.load()], ["Name: Ivan."])

    def test_a_call_that_saves_nothing_is_made_good_by_the_app(self):
        import ruinedfooocus.app.resource_lifecycle  # noqa: F401  The stand-ins sit beside it.
        from tests.test_chat_turns import pipeline_module

        chat = pipeline_module().pipeline()
        chat.llm = SimpleNamespace(runtime_snapshot={"effective": {"context": 8192}})
        told = []
        turn = {
            "history": [{"role": "user", "content": "Remember that my sister is called Vera."}],
            "system": "",
        }
        with patch.object(chat, "process", side_effect=lambda data: told.append(data) or "Done."):
            answer = chat._memory_step(turn, "{}")
        self.assertIn("*Remembered: my sister is called Vera*", answer)
        self.assertIn("Remembered", told[0]["system"])
        self.assertIn("Vera", memories.load()[0]["text"])

    def test_what_a_memory_request_says_besides(self):
        for message, what, other in (
            (
                "Remember that I have two dogs, and what is 2+2?",
                "that I have two dogs",
                "what is 2+2?",
            ),
            ("Запомни, что я пью чай. Как сварить рис?", "что я пью чай.", "Как сварить рис?"),
            ("Hi! Please remember that I live in Lviv.", "that I live in Lviv.", ""),
            ("Forget that I like tea and coffee.", "that I like tea and coffee.", ""),
        ):
            self.assertEqual(memories.change_request(message)[1], what)
            self.assertEqual(memories.beyond_request(message), other)
        self.assertEqual(memories.beyond_request("What is 2+2?"), "")

    def test_the_app_changes_memory_for_a_model_without_the_tool(self):
        memories.change_from_request("Please remember: my name is Ivan and I like cozy anime art.")
        self.assertEqual(len(memories.load()), 2)
        memories.change_from_request("Don't forget my name is Ivan")
        self.assertEqual(len(memories.load()), 2)
        self.assertIn("Forgot", memories.change_from_request("Forget that I like anime."))
        self.assertEqual(
            [row["text"] for row in memories.load()], ['The user said: "my name is Ivan"']
        )


class SavedProjectorTests(unittest.TestCase):
    def test_a_choice_for_another_model_counts_as_auto(self):
        from ruinedfooocus.features.chat import llama_vision

        qwen = "mmproj-Qwen4-35B-A3B-F16.gguf"
        with patch.object(llama_vision, "_known_projectors", return_value={qwen}):
            chosen = {"llama_mmproj": qwen}
            self.assertEqual(llama_vision.projector_setting(chosen), qwen)
            self.assertEqual(llama_vision.projector_setting(chosen, "Qwen4-35B-A3B-Q3.gguf"), qwen)
            self.assertEqual(llama_vision.projector_setting(chosen, "MiniCPM-V-1B.gguf"), "Auto")


class PictureQuestionTests(unittest.TestCase):
    def test_questions_look_and_edits_do_not(self):
        from ruinedfooocus.features.chat.image_tool_requests import asks_about_picture

        for text in (
            "Look at the picture: what is the fox doing?",
            "What is in the image?",
            "Что на картинке?",
            "Опиши фото",
        ):
            self.assertTrue(asks_about_picture(text), text)
        for text in (
            "Put a hat on the fox in the picture",
            "Make the picture brighter",
            "Draw a red fox, photo.",
            "What do you remember about me?",
            "Нарисуй картинку с лисой",
        ):
            self.assertFalse(asks_about_picture(text), text)
