"""Prompt tools keep the user's syntax, text and separators intact."""

from pathlib import Path
import random
import unittest
from unittest.mock import patch

from ruinedfooocus.features.prompting import sdxl_styles, style_catalog
from ruinedfooocus.features.prompting.prompt_preview import apply_preview
from ruinedfooocus.features.prompting.prompt_scheduling import prompt_switch_per_step
from ruinedfooocus.features.prompting.ui_evolve import keep_prompt_syntax, randomize_words

ROOT = Path(__file__).resolve().parents[1]


def source(path):
    return (ROOT / path).read_text(encoding="utf-8")


class PromptSyntaxTests(unittest.TestCase):
    def test_a_schedule_does_not_split_inside_a_weight_or_a_directive(self):
        self.assertEqual(
            prompt_switch_per_step("[(red:1.3) hat:0.5]", 4),
            ["", "", "(red:1.3) hat", "(red:1.3) hat"],
        )
        self.assertEqual(
            prompt_switch_per_step("[(cat:1.2):dog:0.5]", 4),
            ["(cat:1.2)", "(cat:1.2)", "dog", "dog"],
        )
        self.assertEqual(
            prompt_switch_per_step("[cat:(dog:1.2):0.5]", 4),
            ["cat", "cat", "(dog:1.2)", "(dog:1.2)"],
        )
        self.assertEqual(
            prompt_switch_per_step("[(cat:1.2)|dog]", 4),
            ["(cat:1.2)", "dog", "(cat:1.2)", "dog"],
        )
        self.assertEqual(
            prompt_switch_per_step("[<lora:a:1> cat:dog:0.5]", 2), ["<lora:a:1> cat", "dog"]
        )
        # Plain schedules and a stray comparison sign behave as before.
        self.assertEqual(prompt_switch_per_step("[cat:dog:0.5]", 2), ["cat", "dog"])
        self.assertEqual(prompt_switch_per_step("a < b [x|y]", 2), ["a < b x", "a < b y"])

    def test_word_variations_leave_embedding_references_alone(self):
        prompt = "a red cat on a tree, embedding:house, (embedding:foo:1.2)"
        for seed in range(5):
            varied = randomize_words(prompt, 100, rng=random.Random(seed))
            self.assertIn("embedding:house", varied)
            self.assertIn("(embedding:foo:1.2)", varied)

    def test_one_button_variations_keep_alternation_and_schedules(self):
        prompt = "a cat, [dog|bird], [cat:dog:0.5], {red|blue} car"

        def scramble(text):
            self.assertNotIn("[", text)
            self.assertNotIn("{", text)
            return text.upper().replace("A CAT", "a lynx")

        varied = keep_prompt_syntax(prompt, scramble)
        self.assertEqual(varied, "a lynx, [dog|bird], [cat:dog:0.5], {red|blue} CAR")
        # A generator that drops the placeholder does not drop the syntax.
        self.assertEqual(keep_prompt_syntax("x [a|b] y", lambda _: "new words"), "new words, [a|b]")
        # The Evolve panel's One Button mode goes through it.
        from unittest.mock import patch

        from ruinedfooocus.features.prompting.ui_evolve import prompt_variants

        words = iter(f"new words {index}" for index in range(100))
        with patch(
            "ruinedfooocus.features.prompting.one_button.build_dynamic_prompt.createpromptvariant",
            side_effect=lambda text, *args, **kwargs: next(words),
        ):
            variants = prompt_variants("a cat, [dog|bird], {red|blue} car", "One Button", 50, 3)
        self.assertEqual(variants[0], "a cat, [dog|bird], {red|blue} car")
        for variant in variants[1:]:
            self.assertIn("[dog|bird]", variant)
            self.assertIn("{red|blue}", variant)

    def test_appending_to_an_empty_draft_adds_no_empty_prompt(self):
        self.assertEqual(apply_preview("", "", "a cat", append=True), ("a cat", ("", "a cat")))
        combined, _ = apply_preview("a dog", "a dog", "a cat", append=True)
        self.assertIn("a dog", combined)
        self.assertIn("a cat", combined)
        self.assertNotEqual(combined, "a cat")


class StyleTests(unittest.TestCase):
    def test_removing_an_inline_style_leaves_no_stray_separators(self):
        templates = {"Style: Anime": ("{prompt}, anime", "")}
        selected, prompt = style_catalog.resolve_inline_styles(
            "a cat, <style:Anime>, sitting", [], templates
        )
        self.assertEqual((selected, prompt), (["Style: Anime"], "a cat, sitting"))
        selected, prompt = style_catalog.resolve_inline_styles(
            "<style:Anime>, a cat", [], templates
        )
        self.assertEqual(prompt, "a cat")
        # A prompt without a directive is returned exactly as typed.
        untouched = "a cat, , sitting,"
        self.assertEqual(
            style_catalog.resolve_inline_styles(untouched, [], templates)[1], untouched
        )

    def test_pick_random_never_repeats_a_selected_style(self):
        styles = {
            "Style: A": ("{prompt}, aaa", "na"),
            "Style: B": ("{prompt}, bbb", "nb"),
            "Style: Pick Random": ("", ""),
        }
        with patch.object(sdxl_styles, "load_styles", return_value=styles):
            for seed in range(20):
                random.seed(seed)
                prompt, negative = sdxl_styles.apply_style(
                    ["Style: A", "Style: Pick Random"], "a cat", "", None
                )[:2]
                self.assertEqual(prompt.count("aaa"), 1, prompt)
                self.assertIn("bbb", prompt)

    def test_a_style_on_an_empty_prompt_has_no_empty_separator(self):
        styles = {"Style: A": ("render, {prompt}, blender", "")}
        with patch.object(sdxl_styles, "load_styles", return_value=styles):
            prompt = sdxl_styles.apply_style(["Style: A"], "", "", None)[0]
        self.assertEqual(prompt, "render, blender")


class PromptPanelTests(unittest.TestCase):
    def test_no_translation_marker_is_formatted(self):
        # A marker ignores .format(): the user would see "{width}" and "{name}".
        for path in (ROOT / "ruinedfooocus").rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for call in ("translate_ui(", " t("):
                start = 0
                while (start := text.find(call, start)) != -1:
                    depth, index = 0, start + len(call) - 1
                    while index < len(text):
                        depth += text[index] == "("
                        depth -= text[index] == ")"
                        if not depth:
                            break
                        index += 1
                    self.assertFalse(
                        text[index + 1 :].lstrip().startswith(".format("),
                        f"{path.relative_to(ROOT)}: {text[start : start + 60]!r}",
                    )
                    start = index

    def test_describing_in_the_panel_keeps_the_users_prompt(self):
        from unittest.mock import patch

        import gradio as gr

        from ruinedfooocus.features.prompting import ui_caption

        with gr.Blocks(analytics_enabled=False) as app:
            prompt = gr.Textbox(value="my prompt")
            preview = gr.Image(type="filepath")
            ui_caption.add_describe_controls(prompt, preview, allow_upload=True)
        fenced = next(
            fn.fn
            for fn in app.fns.values()
            if getattr(fn.fn, "__name__", None) == "describe_current"
        )
        describe = dict(zip(fenced.__code__.co_freevars, fenced.__closure__, strict=True))[
            "callback"
        ].cell_contents
        result = ("a red fox", ("my prompt", "a red fox"), "undo")
        with patch.object(ui_caption, "describe_image", return_value=result):
            outputs = describe(
                "my prompt", "image.png", None, "auto", "tags", "", None, "standard", True
            )
        # Prompt, history and Undo stay as they were; the panel shows the description.
        for update in outputs[:3]:
            self.assertNotIn("value", update)
        self.assertEqual(outputs[3], "a red fox")

    def test_the_tool_source_status_receives_the_request(self):
        import inspect

        import gradio as gr

        from ui_test_helpers import function_from

        locales = []

        def resolve_locale(request=None):
            locales.append(request)
            return "uk"

        scope = dict(
            gr=gr,
            resolve_locale=resolve_locale,
            source_status_text=lambda sel, img, kind, locale: (sel, kind, locale),
        )
        changed = function_from(
            "ruinedfooocus/features/image_editing/ui.py", "tool_source_changed", scope
        )
        # Gradio passes the request only to a parameter annotated as one.
        self.assertIs(inspect.signature(changed).parameters["request"].annotation, gr.Request)
        request = object()
        self.assertEqual(changed("Canny", "canny", None, request=request), ("Canny", "canny", "uk"))
        self.assertEqual(locales, [request])

    def test_one_button_subtype_lists_follow_the_chosen_subject(self):
        import ast

        import gradio as gr

        from ruinedfooocus.features.prompting.one_button.build_dynamic_prompt import (
            translate_main_subject,
        )
        from ui_test_helpers import function_from

        self.assertEqual(translate_main_subject("--- object - all")[0], "object")
        self.assertEqual(translate_main_subject("concept - event")[0], "concept")
        path = "ruinedfooocus/features/prompting/ui_random.py"
        for kind, subject in (
            ("object", "--- object - all"),
            ("humanoid", "--- human - all"),
            ("concept", "concept - event"),
        ):
            with self.subTest(kind=kind):
                target = "chosensubjectsubtype" + kind
                scope = dict(
                    gr=gr, translate_main_subject=translate_main_subject, **{target: target}
                )
                handler = function_from(path, "subjectsvalueforsubtype" + kind, scope)
                self.assertTrue(handler(subject)[target]["visible"])
                self.assertFalse(handler("all")[target]["visible"])
        # Each handler drives its own list.
        tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
        wiring = {
            next(k.value.id for k in call.keywords if k.arg == "fn"): [
                element.id
                for element in next(k.value for k in call.keywords if k.arg == "outputs").elts
            ]
            for call in ast.walk(tree)
            if isinstance(call, ast.Call)
            and getattr(call.func, "attr", None) == "change"
            and any(
                k.arg == "fn"
                and isinstance(k.value, ast.Name)
                and k.value.id.startswith("subjectsvalueforsubtype")
                for k in call.keywords
            )
        }
        for kind in ("object", "humanoid", "concept"):
            self.assertEqual(
                wiring["subjectsvalueforsubtype" + kind], ["chosensubjectsubtype" + kind]
            )

    def test_a_failed_gallery_run_can_show_its_reason(self):
        import ast

        tree = ast.parse(
            (ROOT / "ruinedfooocus/features/gallery/ui_editing.py").read_text(encoding="utf-8")
        )
        run = next(
            call
            for call in ast.walk(tree)
            if isinstance(call, ast.Call)
            and ast.unparse(call.func) == "self.run.click"
            and call.args
            and ast.unparse(call.args[0]) == "run"
        )
        outputs = next(keyword.value for keyword in run.keywords if keyword.arg == "outputs")
        # Gradio refuses a yield to a component the event does not list.
        self.assertIn("self.notice", [ast.unparse(item) for item in ast.walk(outputs)])


if __name__ == "__main__":
    unittest.main()
