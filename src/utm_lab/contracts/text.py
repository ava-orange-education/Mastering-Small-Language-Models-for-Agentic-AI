"""Guards against private paths and manuscript-sized free text."""

import re

_PRIVATE_TEXT = re.compile(
    r"(^|[\\/])\.\.([\\/]|$)"
    r"|resources[\\/]"
    r"|UTM_Scientific_Knowledge_Base"
    r"|Chapter_\d+\.md"
    r"|Appendix_[A-C]\.md"
    r"|^[A-Za-z]:[\\/]"
    r"|^[\\/]"
)
_MAX_PUBLIC_TEXT = 500


def assert_public_text(value: str, field_name: str) -> None:
    if len(value) > _MAX_PUBLIC_TEXT or "\n" in value or "\r" in value:
        raise ValueError(f"{field_name} rejects manuscript text")
    if _PRIVATE_TEXT.search(value):
        raise ValueError(f"{field_name} rejects private paths")


def assert_relative_storage_key(storage_key: str) -> None:
    assert_public_text(storage_key, "storage_key")
    if storage_key.startswith(("/", "\\")) or "\\" in storage_key:
        raise ValueError("storage_key must be a controlled relative key")
    parts = storage_key.split("/")
    if not storage_key or any(part in {"", ".", ".."} for part in parts):
        raise ValueError("storage_key rejects traversal")
