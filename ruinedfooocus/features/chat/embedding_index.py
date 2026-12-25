"""An index of text passages over llama.cpp's embedding server, with txtai's calls."""

from collections import OrderedDict
import hashlib
import json
import threading
import time

import numpy

# Vectors of passages already read, so the next question about a document searches at once.
# Only numbers, under a hash of the text and of the model with all it is asked with: vectors
# of two models never meet. In memory until Chat's model unloads.
_KEPT_VECTORS = 20_000
_vectors: OrderedDict = OrderedDict()
_lock = threading.Lock()
_READ_AT_ONCE = 64


def forget():
    """Drop the kept vectors and end the embedding server."""
    from ruinedfooocus.backends.llama import embedding_server

    with _lock:
        _vectors.clear()
    embedding_server.stop()


class LlamaIndex:
    def __init__(self, prepared, *, content=False, check=None):
        self.prepared, self.content = prepared, content
        self.check = check  # Stops reading; a later search belongs to another request.
        self.encoder = prepared.settings["encoder"]
        self._model = hashlib.sha256(json.dumps(self.encoder, sort_keys=True).encode()).digest()
        self.keys, self.texts, self.matrix = [], [], None

    def _embed(self, texts, prefix, check=None):
        from ruinedfooocus.backends.llama import embedding_server

        settings = self.prepared.settings
        rows = embedding_server.embed(
            self.prepared.model,
            [prefix + text for text in texts],
            settings.get("runtime") or {},
            gpu=settings["gpu"],
            pooling=self.encoder["pooling"],
            max_tokens=min(self.encoder["max_length"], embedding_server.MAX_TOKENS),
            check=check,
        )
        vectors = numpy.asarray(rows, dtype=numpy.float32)
        expected = self.encoder.get("dimensions")
        if expected and vectors.shape[1] != expected:
            raise RuntimeError(
                f"The document search model answered with {vectors.shape[1]} numbers per text, "
                f"not {expected}. Choose another model in Settings."
            )
        return vectors

    def index(self, documents, seconds=None):
        """Read ``documents`` (texts, or (key, text) pairs), the most promising first. After
        ``seconds`` the ones not read yet stay out; the next call reads on from there.
        Returns the share that is read (0-1)."""
        pairs = [(n, item) if isinstance(item, str) else item for n, item in enumerate(documents)]
        names = [hashlib.sha256(self._model + text.encode("utf-8")).digest() for _, text in pairs]
        with _lock:
            found = {name: _vectors[name] for name in names if name in _vectors}
        missing = list(
            {
                name: text
                for name, (_, text) in zip(names, pairs, strict=True)
                if name not in found
            }.items()
        )
        started, read = time.monotonic(), 0
        while read < len(missing):
            if read and seconds is not None and time.monotonic() - started >= seconds:
                print(
                    f"[Chat] Document search: {len(missing) - read} of {len(pairs)} passages are "
                    "not read yet; the next question reads on."
                )
                break
            # All at once without a limit: the graphics card is then started only once.
            count = len(missing) if seconds is None else _READ_AT_ONCE
            part = missing[read : read + count]
            vectors = self._embed(
                [text for _, text in part], self.encoder["document_prefix"], self.check
            )
            new = {name: vector for (name, _), vector in zip(part, vectors, strict=True)}
            found.update(new)
            with _lock:
                _vectors.update(new)
                while len(_vectors) > _KEPT_VECTORS:
                    _vectors.popitem(last=False)
            read += len(part)
        rows = [
            (key, text, found[name])
            for name, (key, text) in zip(names, pairs, strict=True)
            if name in found
        ]
        self.keys = [key for key, _, _ in rows]
        self.texts = [text for _, text, _ in rows] if self.content else []
        self.matrix = numpy.stack([vector for _, _, vector in rows]) if rows else None
        return len(rows) / len(pairs) if pairs else 1.0

    def search(self, question, limit=3):
        """[(key, score)], best first; with ``content`` [{"id", "text", "score"}]."""
        if self.matrix is None:
            return []
        scores = self.matrix @ self._embed([question], self.encoder["query_prefix"])[0]
        best = numpy.argsort(-scores, kind="stable")[:limit]
        if self.content:
            return [
                {"id": self.keys[i], "text": self.texts[i], "score": float(scores[i])} for i in best
            ]
        return [(self.keys[i], float(scores[i])) for i in best]

    def close(self):
        self.keys, self.texts, self.matrix = [], [], None
