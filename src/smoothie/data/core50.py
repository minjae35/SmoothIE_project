"""CORe50 development and sealed test partitions.

Development is the only partition this pipeline will score. The test
categories and sessions are named so they can be rejected.
"""

from __future__ import annotations

DEV_CATEGORIES = (2, 5, 8)
DEV_GALLERY_SESSION = 2
DEV_QUERY_SESSIONS = (4, 6)
TEST_CATEGORIES = (1, 3, 4, 6, 7, 9, 10)
TEST_GALLERY_SESSION = 1
TEST_QUERY_SESSIONS = (3, 7, 10)
DEV_FULL_GALLERY = 15
TEST_FULL_GALLERY = 35
SAME_CATEGORY_GALLERY = 5


def development_protocol() -> dict:
    return {
        "split": "development",
        "categories": list(DEV_CATEGORIES),
        "gallery_session": DEV_GALLERY_SESSION,
        "query_sessions": list(DEV_QUERY_SESSIONS),
        "full_gallery": DEV_FULL_GALLERY,
        "same_category_gallery": SAME_CATEGORY_GALLERY,
    }


def test_protocol() -> dict:
    return {
        "split": "test",
        "categories": list(TEST_CATEGORIES),
        "gallery_session": TEST_GALLERY_SESSION,
        "query_sessions": list(TEST_QUERY_SESSIONS),
        "full_gallery": TEST_FULL_GALLERY,
        "same_category_gallery": SAME_CATEGORY_GALLERY,
    }


def assert_development(protocol: dict) -> None:
    if protocol.get("split") != "development":
        raise RuntimeError("CORe50 test is sealed until final evaluation")
    categories = set(protocol.get("categories", []))
    if categories != set(DEV_CATEGORIES):
        raise RuntimeError("CORe50 development categories are 2, 5 and 8")
    if categories & set(TEST_CATEGORIES):
        raise RuntimeError("CORe50 test categories are sealed")
    queries = tuple(protocol.get("query_sessions", []))
    if protocol.get("gallery_session") != DEV_GALLERY_SESSION or queries != DEV_QUERY_SESSIONS:
        raise RuntimeError("unused CORe50 session combination")
