"""Static layout contracts and native Gradio structure; no rendered acceptance."""

import ast
from pathlib import Path
import re
import subprocess
import unittest

import gradio as gr

ROOT = Path(__file__).resolve().parents[1]
CSS = (ROOT / "ruinedfooocus/ui/assets/ui.css").read_text(encoding="utf-8")
SHELL_CSS = (ROOT / "ruinedfooocus/ui/assets/shell.css").read_text(encoding="utf-8")


def split_selectors(value):
    depth, start = 0, 0
    for index, character in enumerate(value):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif character == "," and depth == 0:
            yield value[start:index].strip()
            start = index + 1
    yield value[start:].strip()


def rules(selector, css=CSS):
    return [
        declarations
        for selectors, declarations in re.findall(
            r"([^{}]+)\{([^{}]*)\}", re.sub(r"/\*.*?\*/", "", css, flags=re.S)
        )
        if selector in split_selectors(selectors)
    ]


def layout_node(node, component_id):
    if node["id"] == component_id:
        return node
    return next(
        (
            found
            for child in node.get("children", [])
            if (found := layout_node(child, component_id))
        ),
        None,
    )


class ResponsiveUILayoutTests(unittest.TestCase):
    def test_slider_header_wraps_before_value_controls_squeeze_scaled_help(self):
        selector = ':is(#app-tabs, #image-stage) .block:has(input[type="range"]) .head'
        header = rules(selector)[0]
        self.assertIn("display: flex", header)
        self.assertIn("flex-wrap: wrap", header)
        label = rules(f"{selector} > label")[0]
        basis = re.search(r"flex:\s*1\s+1\s+([\d.]+)rem", label)
        self.assertIsNotNone(basis)
        for available, root_font, value_width, gap, wraps in (
            (300, 32, 170, 16, True),
            (740, 32, 170, 16, False),
            (300, 16, 85, 8, False),
        ):
            with self.subTest(available=available, root_font=root_font):
                self.assertEqual(float(basis[1]) * root_font + value_width + gap > available, wraps)
        value = rules(f"{selector} > .tab-like-container")[0]
        self.assertIn("flex: 0 1 auto", value)
        self.assertIn("margin-inline-start: auto", value)
        for declarations in (label, value):
            self.assertIn("max-width: 100%", declarations)
            self.assertNotRegex(declarations, r"font-size|overflow:\s*hidden")

    def test_chat_fit_uses_available_space_and_scales_with_the_user_font(self):
        native_assets = Path(gr.__file__).resolve().parent / "templates/frontend/assets"
        result = subprocess.run(
            ["node", "tests/test_chat_splitter.js", str(native_assets)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_chat_header_is_the_native_heading_and_description_without_a_setup_action(self):
        tree = ast.parse((ROOT / "ruinedfooocus/features/chat/ui.py").read_text(encoding="utf-8"))
        conversation = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.With)
            and any(
                isinstance(item.context_expr, ast.Call)
                and any(
                    key.arg == "elem_id"
                    and isinstance(key.value, ast.Constant)
                    and key.value.value == "chat-conversation"
                    for key in item.context_expr.keywords
                )
                for item in node.items
            )
        )
        header = [
            node
            for node in conversation.body
            if isinstance(node, (ast.Expr, ast.Assign))
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) in ("gr.HTML", "gr.Button")
        ][:3]
        native = ast.fix_missing_locations(
            ast.Module(
                body=[ast.With(items=conversation.items, body=header, type_comment=None)],
                type_ignores=[],
            )
        )
        with gr.Blocks(analytics_enabled=False) as demo:
            exec(compile(native, "native Chat header", "exec"), {"gr": gr, "translate_ui": str})
        header_components = [
            entry for entry in demo.config["components"] if entry["type"] in ("html", "button")
        ]
        # Model choice and loading live in the side panel, not under the heading.
        self.assertEqual([entry["type"] for entry in header_components][:2], ["html", "html"])
        self.assertNotIn(
            "chat-setup-model", [entry["props"].get("elem_id") for entry in header_components]
        )
        self.assertNotIn(
            "Choose / load model",
            (ROOT / "ruinedfooocus/features/chat/ui.py").read_text(encoding="utf-8"),
        )
        self.assertIn("<h1>", header_components[0]["props"]["value"])
        self.assertIn("<p>", header_components[1]["props"]["value"])
        self.assertFalse(rules("#chat-setup-model", SHELL_CSS))

    def test_tabs_and_sibling_image_stage_share_tokens_and_scoped_controls(self):
        scope = ":is(#app-tabs, #image-stage)"
        self.assertNotIn("#app-tabs", CSS.replace(scope, "shared-root"))
        self.assertIn("--rf-preview-height:", rules(scope)[0])
        self.assertIn("--rf-action-height:", rules(scope)[0])
        for selector in (
            f"{scope} .rf-actions > button",
            f"{scope} #prompt-actions",
            f"{scope} #prompt-row",
            f"{scope} textarea",
            f"{scope} button:focus-visible",
        ):
            self.assertTrue(rules(selector), selector)
        # Navigation owns whether this sibling stage is shown. Scoping must not
        # introduce a root display/visibility rule that defeats Gradio updates.
        for root in rules(scope):
            self.assertNotRegex(root, r"(?:^|;)\s*(?:display|visibility|opacity)\s*:")

    def test_common_actions_and_legacy_aliases_share_one_wrapping_rule(self):
        common = rules(":is(#app-tabs, #image-stage) .rf-actions")
        self.assertEqual(len(common), 1)
        self.assertRegex(common[0], r"flex-wrap:\s*wrap")
        self.assertRegex(common[0], r"align-items:\s*stretch")
        for alias in (
            "#chat-controls .rf-chat-actions",
            "#chat-message-actions",
            "#prompt-tools .rf-prompt-actions",
            "#browser-actions",
            "#one-button-actions",
        ):
            self.assertEqual(rules(alias), common, alias)
        buttons = rules(":is(#app-tabs, #image-stage) .rf-actions > button")[0]
        self.assertIn("min-height: var(--rf-action-height)", buttons)
        self.assertIn("max-inline-size: 100%", buttons)
        self.assertIn("white-space: normal", buttons)
        self.assertIn("word-break: normal", buttons)
        self.assertNotRegex(buttons, r"font-size|max-height|overflow:\s*hidden")
        compact = rules(":is(#app-tabs, #image-stage) .rf-actions-compact > button")[0]
        self.assertRegex(compact, r"flex:\s*0\s+1\s+auto\s*!important")

    def test_native_action_buttons_are_direct_children_and_filters_have_a_form(self):
        with gr.Blocks(analytics_enabled=False) as demo:
            with gr.Row(elem_classes=["rf-actions", "rf-actions-compact"]) as actions:
                gr.Button("Refresh")
                gr.Button("Завантажити вибрані файли")
            with gr.Row(elem_classes=["rf-filters"]) as filters:
                for label in ("Category", "Workflow", "Quantization"):
                    gr.Dropdown(["All"], value="All", label=label)
        components = {entry["id"]: entry for entry in demo.config["components"]}
        action_children = layout_node(demo.config["layout"], actions._id)["children"]
        self.assertEqual(
            [components[item["id"]]["type"] for item in action_children], ["button"] * 2
        )
        self.assertEqual(
            components[actions._id]["props"]["elem_classes"], ["rf-actions", "rf-actions-compact"]
        )
        filter_children = layout_node(demo.config["layout"], filters._id)["children"]
        self.assertEqual(len(filter_children), 1)
        form = filter_children[0]
        self.assertEqual(components[form["id"]]["type"], "form")
        self.assertEqual(
            [components[item["id"]]["type"] for item in form["children"]], ["dropdown"] * 3
        )
        for selector in (
            ":is(#app-tabs, #image-stage) .rf-filters > *",
            ":is(#app-tabs, #image-stage) .rf-filters > .form > *",
        ):
            cell = rules(selector)[0]
            self.assertIn("min-inline-size: min(100%, 12rem) !important", cell)
            self.assertIn("max-inline-size: 100%", cell)
        wrapper = rules(":is(#app-tabs, #image-stage) .rf-filters > .form")[0]
        self.assertIn("display: flex", wrapper)
        self.assertIn("flex-wrap: wrap", wrapper)

    def test_phone_pagination_rules_match_the_actual_native_gallery_row(self):
        tree = ast.parse(
            (ROOT / "ruinedfooocus/features/gallery/ui.py").read_text(encoding="utf-8")
        )
        row = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.With)
            and any(
                isinstance(item.context_expr, ast.Call)
                and any(
                    key.arg == "elem_id"
                    and isinstance(key.value, ast.Constant)
                    and key.value.value == "browser-pagination"
                    for key in item.context_expr.keywords
                )
                for item in node.items
            )
        )
        scope = {"gr": gr, "t": lambda text: text, "pages": 3}
        with gr.Blocks(analytics_enabled=False) as demo:
            exec(
                compile(ast.Module(body=[row], type_ignores=[]), "native gallery pager", "exec"),
                scope,
            )
        components = {entry["id"]: entry for entry in demo.config["components"]}
        children = layout_node(demo.config["layout"], scope["pagination"]._id)["children"]
        # Gradio uses a Form only when the Number requests a container. Both
        # native layouts must put that same editable field in the middle cell.
        page = scope["ib_page"]
        page_type = "form" if page.container else "number"
        self.assertEqual(
            [components[item["id"]]["type"] for item in children],
            ["button", page_type, "markdown", "button"],
        )
        page_node = children[1]["children"][0] if page.container else children[1]
        self.assertEqual(page_node["id"], page._id)
        self.assertEqual(page.label, "Page")
        self.assertTrue(page.interactive is not False)
        self.assertEqual(children[-1]["id"], scope["next_page"]._id)
        self.assertIn("grid-column: 2", rules("#browser-pagination > #browser-page")[0])
        self.assertIn("grid-column: 1 / -1", rules("#browser-page-total")[-1])
        self.assertIn("grid-column: 3", rules("#browser-pagination > button:last-child")[0])
        # Gradio's unlayered row and Markdown rules beat plain declarations:
        # the row stretched to 66px and the counter's text sat a line low.
        self.assertIn("align-items: center !important", rules("#browser-pagination")[0])
        self.assertIn("height: 44px !important", " ".join(rules("#browser-page input")))
        self.assertIn("display: contents !important", rules("#browser-page-total span.md")[0])
        self.assertIn("margin: 0 !important", rules("#browser-page-total p")[0])
        # Slider labels sit on their value box's line; checkboxes beside
        # labelled fields sit on the fields' line, not on their labels' line.
        head = ":is(#app-tabs, #image-stage) .wrap > .head"
        self.assertIn("align-items: center !important", rules(head)[0])
        self.assertIn("margin-bottom: 0 !important", rules(head + " > label > span")[0])
        compact = re.sub(r"\s+", " ", CSS)
        self.assertIn("justify-content: flex-end", compact[compact.index("A checkbox in a row") :])
        self.assertIn("top: calc((var(--rf-inline-control-height) - 22px) / 2) !important", compact)
        phone = rules("#browser-pagination")[-1]
        self.assertIn("minmax(0, 4.5rem)", phone)
        start = CSS.index("#browser-pagination {", CSS.index("@media (max-width: 600px)"))
        self.assertGreater(CSS.rfind("@media (max-width: 600px)", 0, start), 0)

    def test_gallery_browse_controls_precede_the_grid_and_selection_actions(self):
        tree = ast.parse(
            (ROOT / "ruinedfooocus/features/gallery/ui.py").read_text(encoding="utf-8")
        )

        def container_id(node):
            if not isinstance(node, ast.With):
                return None
            for item in node.items:
                call = item.context_expr
                if isinstance(call, ast.Call):
                    for kw in call.keywords:
                        if kw.arg == "elem_id" and isinstance(kw.value, ast.Constant):
                            return kw.value.value
            return None

        layout = next(node for node in ast.walk(tree) if container_id(node) == "browser-layout")
        self.assertEqual(
            [container_id(child) for child in layout.body],
            ["browser-toolbar", "browser-images", "browser-controls"],
        )
        self.assertIn(
            "grid-column: 1 / -1",
            rules("#browser-layout > #browser-toolbar", SHELL_CSS)[0],
        )

    def test_narrow_tabs_do_not_keep_an_unbounded_minimum_or_duplicate_slider_rules(self):
        # shell.css loads after ui.css; only a rule there with two IDs outranks the
        # segmented `:is(#app-tabs .tabitem, #image-stage) .tab-container` layout.
        side = "#image-stage #generation-controls .tab-container"
        self.assertEqual(rules("#generation-controls .tab-container.wrap"), [])
        self.assertIn("inline-size: 100%", rules(side, SHELL_CSS)[0])
        self.assertIn("repeat(6, minmax(0, 1fr))", rules(side, SHELL_CSS)[0])
        self.assertIn("grid-column: span 2", rules(side + ' > [role="tab"]', SHELL_CSS)[0])
        self.assertIn(
            "grid-column: span 3",
            rules(
                "#image-stage:not(.rf-editor) #generation-controls .tab-container"
                ' > [role="tab"]:nth-child(n + 4)',
                SHELL_CSS,
            )[0],
        )
        self.assertEqual(len(rules(":is(#app-tabs, #image-stage) .tab-like-container")), 1)
        self.assertEqual(len(rules("#chat-message-input textarea")), 1)
        self.assertIn(
            "min-height: var(--rf-inline-control-height)",
            rules(":is(#app-tabs, #image-stage) .tab-like-container")[0],
        )
        self.assertIn("outline:", rules(":is(#app-tabs, #image-stage) button:focus-visible")[0])
        self.assertIn("resize: vertical", rules("textarea")[0])


if __name__ == "__main__":
    unittest.main()
