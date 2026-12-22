"""Chat turns on the worker (Memory or Image on): live text, Stop, and names used twice."""

import ast
import unittest
from pathlib import Path

from ruinedfooocus.server.routes import chat

ROOT = Path(__file__).resolve().parents[1] / "ruinedfooocus"


def shown_by(texts):
    """What the page shows after each of ``texts``, from the stream events alone."""
    sent, page, steps = "", "", []
    for text in texts:
        update, sent = chat._live_update(sent, text)
        if update and "replace" in update:
            page = update["replace"]
        elif update:
            page += update["choices"][0]["delta"]["content"]
        steps.append(page)
    return steps


class LiveTextTests(unittest.TestCase):
    def test_thinking_and_answer_grow_while_they_are_written(self):
        steps = shown_by(
            [
                "<think>Let</think>\n\n",
                "<think>Let me see</think>\n\n",
                "<think>Let me see</think>\n\nThe",
                "<think>Let me see</think>\n\nThe light",
            ]
        )
        self.assertEqual(
            steps,
            [
                "<think>Let",
                "<think>Let me see",
                "<think>Let me see</think>\n\nThe",
                "<think>Let me see</think>\n\nThe light",
            ],
        )

    def test_text_after_a_tool_call_replaces_the_text_before_it(self):
        self.assertEqual(
            shown_by(["I will save that.", "Saved", "Saved."]),
            ["I will save that.", "Saved", "Saved."],
        )


class StopTests(unittest.TestCase):
    def test_stop_ends_a_worker_turn(self):
        ended = []
        turn = chat._WorkerTurn(lambda: ended.append(True))
        self.assertFalse(turn.cancelled.is_set())
        turn.cancelled.set()
        self.assertTrue(turn.cancelled.is_set())
        self.assertEqual(ended, [True])


class ShadowedFunctionTests(unittest.TestCase):
    def test_no_variable_takes_the_name_of_a_function_beside_it(self):
        # "look = small and ..." replaced the function look(): every picture question failed.
        found = []
        for path in ROOT.rglob("*.py"):
            for scope in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not isinstance(scope, ast.FunctionDef | ast.AsyncFunctionDef):
                    continue
                names, values, stack = set(), {}, list(scope.body)
                while stack:
                    node = stack.pop()
                    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                        names.add(node.name)
                        continue
                    if isinstance(node, ast.Lambda | ast.ClassDef):
                        continue
                    if isinstance(node, ast.Assign) and isinstance(
                        node.value, ast.BoolOp | ast.Compare | ast.Constant
                    ):
                        for target in node.targets:
                            if isinstance(target, ast.Name):
                                values[target.id] = node.lineno
                    stack.extend(ast.iter_child_nodes(node))
                found += [f"{path.name}:{values[n]} {n}" for n in names & values.keys()]
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
