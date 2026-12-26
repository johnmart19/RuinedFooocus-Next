"""Bounded text attachments of one chat request. No document paths or URLs."""

from base64 import b64decode
from binascii import Error as Base64Error
from dataclasses import dataclass, field
from pathlib import PurePath
from unicodedata import category

from ruinedfooocus.features.chat.document_extraction import (
    DOCUMENT_SUFFIXES,
    MAX_DOCUMENT_BYTES,
    extract_document,
)


MAX_FILES = 4
MAX_FILE_BYTES = 256 * 1024
ATTACHMENT_SUFFIXES = (".txt", ".md", ".csv", ".json", *DOCUMENT_SUFFIXES)
_TEXT_FILENAME_ERROR = (
    "Attach a .txt, .md, .csv, .json, text PDF or DOCX file with a plain filename."
)


@dataclass(frozen=True)
class Attachment:
    source: str
    name: str
    text: str = field(repr=False)
    size: int
    pages: tuple = ()


def plain_filename(name, suffixes):
    return (
        isinstance(name, str)
        and 1 <= len(name) <= 120
        and name == name.strip()
        and not any(char in "/\\:" or category(char).startswith("C") for char in name)
        and PurePath(name).suffix.lower() in suffixes
    )


def decode_upload_bytes(payload, maximum, limit_error):
    if not isinstance(payload, str) or len(payload) > 4 * ((maximum + 2) // 3):
        raise ValueError(limit_error)
    try:
        raw = b64decode(payload, validate=True)
    except (Base64Error, ValueError) as error:
        raise ValueError(
            "This file cannot be read as text. Save it as UTF-8 text, then attach it again."
        ) from error
    if len(raw) > maximum:
        raise ValueError(limit_error)
    return raw


def decode_upload(payload, maximum, limit_error):
    raw = decode_upload_bytes(payload, maximum, limit_error)
    try:
        return raw.decode("utf-8-sig"), len(raw)
    except UnicodeDecodeError as error:
        raise ValueError(
            "This file cannot be read as text. Save it as UTF-8 text, then attach it again."
        ) from error


def text_source(name, text, size, pages=()):
    if not plain_filename(name, ATTACHMENT_SUFFIXES):
        raise ValueError(_TEXT_FILENAME_ERROR)
    document = PurePath(name).suffix.lower() in DOCUMENT_SUFFIXES
    if size > (MAX_DOCUMENT_BYTES if document else MAX_FILE_BYTES):
        raise ValueError("Each attachment must be 256 KiB or smaller.")
    # Form feeds are page breaks in plain-text documents, not binary data.
    if not text.strip() or any(category(char) == "Cc" and char not in "\n\r\t\f" for char in text):
        raise ValueError("This file is empty or is not plain text. Attach another one.")
    return name, text.replace("\r\n", "\n").replace("\r", "\n"), size, pages


def decode_files(files):
    if (
        not isinstance(files, list)
        or not 1 <= len(files) <= MAX_FILES
        or not all(isinstance(file, dict) for file in files)
    ):
        raise ValueError("Select one to four text attachments.")
    decoded = []
    for file in files:
        name = file.get("name")
        if not plain_filename(name, ATTACHMENT_SUFFIXES):
            raise ValueError(_TEXT_FILENAME_ERROR)
        suffix = PurePath(name).suffix.lower()
        if suffix in DOCUMENT_SUFFIXES:
            raw = decode_upload_bytes(
                file.get("data"),
                MAX_DOCUMENT_BYTES,
                "This document is too large: at most 64 MB.",
            )
            text, pages = extract_document(raw, suffix)
            decoded.append(text_source(name, text, max(len(raw), len(text.encode("utf-8"))), pages))
        else:
            text, size = decode_upload(
                file.get("data"), MAX_FILE_BYTES, "Each attachment must be 256 KiB or smaller."
            )
            decoded.append(text_source(name, text, size))
    return decoded
