from __future__ import annotations

import unicodedata

import pytest

from documind.domain.text import fold_case, fold_language_for, normalize, normalize_filename


def test_builtin_casefold_pitfall_is_real() -> None:
    # This is the bug that fold_case exists to fix.
    assert "İ".casefold() == "i\u0307"


@pytest.mark.parametrize(
    ("text", "neutral", "tr"),
    [
        ("İSTANBUL", "istanbul", "istanbul"),
        ("İzin", "izin", "izin"),
        ("IŞIK", "işik", "ışık"),
        ("ılık", "ılık", "ılık"),
        ("ĞÜŞÖÇ", "ğüşöç", "ğüşöç"),
        ("Straße", "strasse", "strasse"),
        ("IT Policy", "it policy", "ıt policy"),
    ],
)
def test_fold_case(text: str, neutral: str, tr: str) -> None:
    assert fold_case(text) == neutral
    assert fold_case(text, "tr") == tr
    assert "\u0307" not in fold_case(text) + fold_case(text, "tr")


def test_decomposed_dotted_capital_i_is_folded() -> None:
    decomposed = unicodedata.normalize("NFD", "İzin")
    assert decomposed.startswith("I\u0307")
    assert fold_case(decomposed) == "izin"
    assert fold_case(decomposed, "tr") == "izin"


def test_normalize_ligatures_and_whitespace() -> None:
    assert normalize("ﬁnal\u00a0\u00a0rapor\u200b") == "final rapor"
    assert normalize("satır 1\nsatır 2") == "satır 1\nsatır 2"


def test_fold_language_for_collection_config() -> None:
    assert fold_language_for("turkish") == "tr"
    assert fold_language_for("english") == "neutral"
    assert fold_language_for("simple") == "neutral"


def test_filename_is_nfc_normalised() -> None:
    nfd = unicodedata.normalize("NFD", "İş Kanunu çalışma.pdf")
    nfc = unicodedata.normalize("NFC", "İş Kanunu çalışma.pdf")
    assert nfd != nfc
    assert normalize_filename(nfd) == nfc


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("C:\\fakepath\\rapor.pdf", "rapor.pdf"),
        ("../../etc/passwd", "passwd"),
        ("ad\x00\x1fı.md", "adı.md"),
        ("  boşluk.md  ", "boşluk.md"),
    ],
)
def test_filename_strips_paths_and_control_chars(raw: str, expected: str) -> None:
    assert normalize_filename(raw) == expected
