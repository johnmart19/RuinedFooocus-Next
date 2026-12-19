"""Which ComfyUI text encoders parse "(text:1.5)" prompt weights, asked of ComfyUI.

ComfyUI is not importable in CPU checks: these stand-ins copy the shapes of its
tokenizers (sd1_clip.SDTokenizer parses weights, SD1Tokenizer wraps one)."""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.backends.comfy import text_weights

WORDS = {"a": 1, "cat": 2, "(": 10, ":": 11, "1.5": 12, ")": 13}


def _ids(text):
    return [
        WORDS[word]
        for word in text.replace("(", "( ").replace(":", " : ").replace(")", " )").split()
    ]


class SDTokenizer:
    def __init__(self, embedding_directory=None, tokenizer_data=None):
        pass

    def tokenize_with_weights(self, text, **kwargs):
        if kwargs.get("disable_weights"):
            return [[(i, 1.0) for i in _ids(text)]]
        plain = text.replace("(", "").replace(")", "").replace(":1.5", "")
        return [[(i, 1.5 if i == 2 and "(" in text else 1.0) for i in _ids(plain)]]


class SD1Tokenizer:
    def __init__(self, embedding_directory=None, tokenizer_data=None, tokenizer=SDTokenizer):
        self.inner = tokenizer(embedding_directory, tokenizer_data)

    def tokenize_with_weights(self, text, **kwargs):
        return {"l": self.inner.tokenize_with_weights(text, **kwargs)}


SD1 = ModuleType("comfy.sd1_clip")
SD1.SDTokenizer, SD1.SD1Tokenizer = SDTokenizer, SD1Tokenizer


class ChatTemplateTokenizer(SDTokenizer):
    """Qwen-Image's shape: the template goes in with weights turned off."""

    def tokenize_with_weights(self, text, **kwargs):
        return super().tokenize_with_weights(text, disable_weights=True, **kwargs)


class TwoEncodersTokenizer:
    """Kandinsky 5's shape: a chat encoder (literal) beside CLIP-L (parses)."""

    def __init__(self, embedding_directory=None, tokenizer_data=None):
        self.chat = ChatTemplateTokenizer()
        self.clip = SDTokenizer()

    def tokenize_with_weights(self, text, **kwargs):
        return {
            "qwen": self.chat.tokenize_with_weights(text),
            "l": self.clip.tokenize_with_weights(text),
        }


class ParsesButFlattensTokenizer(TwoEncodersTokenizer):
    """Anima's shape: both parse the syntax; one stream keeps every weight at 1.0."""

    def tokenize_with_weights(self, text, **kwargs):
        qwen = [[(i, 1.0) for i, _ in batch] for batch in self.clip.tokenize_with_weights(text)]
        return {"qwen": qwen, "t5": self.clip.tokenize_with_weights(text)}


class FileTokenizer(SDTokenizer):
    """Built from the encoder's own tokenizer file, which a probe does not have."""

    def __init__(self, embedding_directory=None, tokenizer_data=None):
        raise ValueError("invalid tokenizer")


class LiteralInnerTokenizer(FileTokenizer):
    def tokenize_with_weights(self, text, **kwargs):
        return super().tokenize_with_weights(text, disable_weights=True, **kwargs)


class WrapperTokenizer(SD1Tokenizer):
    """Lens's shape: a wrapper naming a literal inner tokenizer."""

    def __init__(self, embedding_directory=None, tokenizer_data=None):
        super().__init__(embedding_directory, tokenizer_data, tokenizer=LiteralInnerTokenizer)


class OwnTokensTokenizer(FileTokenizer):
    """SenseNova's shape: builds its tokens itself, every weight 1.0."""

    def tokenize_with_weights(self, text, **kwargs):
        return {"s": [[(i, 1.0) for i in self.encode(text)]]}


def _config(tokenizer):
    class Config:
        def clip_target(self, state_dict=None):
            state_dict = state_dict or {}
            return SimpleNamespace(tokenizer=tokenizer)

    return Config


class PicksByWeights:
    """Flux 2's shape: the tokenizer depends on the encoder found in the weights."""

    def clip_target(self, state_dict=None):
        state_dict = state_dict or {}
        if "a" in state_dict:
            return comfy.text_encoders.fake.LiteralInnerTokenizer  # noqa: F821
        raise ValueError("no encoder in an empty state dict")


class TextWeightTests(unittest.TestCase):
    def setUp(self):
        text_weights.honours_weights.cache_clear()
        self.addCleanup(text_weights.honours_weights.cache_clear)

    def ask(self, name, **classes):
        fake = ModuleType("comfy.text_encoders.fake")
        fake.LiteralInnerTokenizer = LiteralInnerTokenizer
        modules = {
            "comfy": ModuleType("comfy"),
            "comfy.sd1_clip": SD1,
            "comfy.supported_models": SimpleNamespace(**classes),
            "comfy.text_encoders": ModuleType("comfy.text_encoders"),
            "comfy.text_encoders.fake": fake,
        }
        with patch.dict(sys.modules, modules):
            return text_weights.honours_weights(name)

    def test_clip_parses_weights(self):
        self.assertIs(self.ask("SDXL", SDXL=_config(SD1Tokenizer)), True)

    def test_a_chat_template_takes_them_literally(self):
        self.assertIs(self.ask("QwenImage", QwenImage=_config(ChatTemplateTokenizer)), False)

    def test_one_literal_encoder_makes_the_prompt_literal(self):
        self.assertIs(self.ask("Kandinsky5", Kandinsky5=_config(TwoEncodersTokenizer)), False)

    def test_parsing_without_applying_the_weight_still_parses(self):
        self.assertIs(self.ask("Anima", Anima=_config(ParsesButFlattensTokenizer)), True)

    def test_without_its_files_the_source_decides(self):
        self.assertIs(self.ask("Wan", Wan=_config(FileTokenizer)), True)
        text_weights.honours_weights.cache_clear()
        self.assertIs(self.ask("Lens", Lens=_config(WrapperTokenizer)), False)
        text_weights.honours_weights.cache_clear()
        self.assertIs(self.ask("SenseNova", SenseNova=_config(OwnTokensTokenizer)), False)

    def test_a_class_that_picks_its_tokenizer_asks_every_candidate(self):
        self.assertIs(self.ask("Flux2", Flux2=PicksByWeights), False)

    def test_unknown_classes_are_unknown(self):
        self.assertIsNone(self.ask("Missing"))
        self.assertIsNone(text_weights.honours_weights(None))


if __name__ == "__main__":
    unittest.main()
