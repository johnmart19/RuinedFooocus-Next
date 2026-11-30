"""Deeply nested safetensors headers are refused on every Python version."""

from pathlib import Path
import tempfile
import unittest

from ruinedfooocus.features.models.model_identity import read_safetensors_header


class HeaderNestingTests(unittest.TestCase):
    def write(self, raw):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = folder / "model.safetensors"
        path.write_bytes(len(raw).to_bytes(8, "little") + raw)
        return path

    def test_deep_metadata_is_refused_even_when_json_parses_it(self):
        # Python 3.14 parses this without RecursionError; copy.deepcopy would not.
        raw = b'{"__metadata__":' + b"[" * 20000 + b"0" + b"]" * 20000 + b"}"
        with self.assertRaisesRegex(ValueError, "nesting limit"):
            read_safetensors_header(self.write(raw))

    def test_ordinary_header_is_returned(self):
        raw = (
            b'{"__metadata__":{"format":"pt"},"w":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}'
        )
        header = read_safetensors_header(self.write(raw + b"  "))
        self.assertEqual(header["__metadata__"], {"format": "pt"})


if __name__ == "__main__":
    unittest.main()
