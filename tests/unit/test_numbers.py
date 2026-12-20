"""Number parsing for the numeric consistency check (ADR-0005).

The source sentences are quoted verbatim from the frozen eval corpus (ADR-0013):
İş Kanunu 4857, KVKK 6698, NIST AI RMF 1.0 and NIST CSF 2.0.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from documind.domain.text import format_number, looks_turkish, parse_numbers


def nums(text: str, *, lenient: bool) -> set[str]:
    return {format_number(v) for v in parse_numbers(text, lenient=lenient)}


# --------------------------------------------------------------------------- frozen corpus


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # İş Kanunu: the q16 case (qa_v1 reference: Madde 41).
        ("Fazla çalışma süresinin toplamı bir yılda ikiyüzyetmiş saatten fazla olamaz.", "270"),
        # İş Kanunu: "yirmidört" written as one word.
        ("yedi günlük bir zaman dilimi içinde kesintisiz en az yirmidört saat dinlenme", "24"),
        # İş Kanunu: "onaltı", "onsekiz".
        ("onaltı yaşını doldurmuş fakat onsekiz yaşını bitirmemiş", "16"),
        ("onaltı yaşını doldurmuş fakat onsekiz yaşını bitirmemiş", "18"),
        # İş Kanunu: "yedibuçuk", a half joined to the number.
        ("Saat ücreti ile çalışan işçilerin tatil günü ücreti saat ücretinin yedibuçuk katıdır.",
         "7.5"),
        # İş Kanunu: two words with a half.
        ("haftalık otuz yedi buçuk saati aşan her bir saat fazla çalışma", "37.5"),
        # İş Kanunu: a percentage written out.
        ("normal çalışma ücretinin saat başına düşen miktarının yüzde yirmibeş yükseltilmesiyle",
         "25"),
        # İş Kanunu: "yüzde ellisine", a suffixed number word.
        ("sermayesinin en az yüzde ellisine sahip oldukları ortaklıklarda", "50"),
        # İş Kanunu: "kırkbeş".
        ("Fazla çalışma, Kanunda yazılı koşullar çerçevesinde, haftalık kırkbeş saati aşan "
         "çalışmalardır.", "45"),
        # İş Kanunu: a compound over two words.
        ("Onbeş yıl (dahil) ve daha fazla olanlara yirmialtı günden, Az olamaz.", "26"),
        # İş Kanunu: two separate amounts in one sentence.
        ("birinci doğumda altmış gün, ikinci doğumda yüz yirmi gün", "120"),
        ("birinci doğumda altmış gün, ikinci doğumda yüz yirmi gün", "60"),
        # NIST AI RMF: English words.
        ("Part 2 comprises the Core of the Framework. It describes four specific functions", "4"),
        ("a cross-cutting function to inform and be infused throughout the other three functions",
         "3"),
        # NIST CSF 2.0.
        ("to inform efforts under all six Functions", "6"),
    ],
)  # fmt: skip
def test_corpus_number_words_are_found_in_sources(source: str, expected: str) -> None:
    assert expected in nums(source, lenient=True)


def test_q16_wrong_number_is_not_in_its_source() -> None:
    source = "Fazla çalışma süresinin toplamı bir yılda ikiyüzyetmiş saatten fazla olamaz."
    answer = "Bu sınırın üzerinde bir yılda en fazla 260 saat ek çalışma yaptırılabilir."
    assert nums(answer, lenient=False) - nums(source, lenient=True) == {"260"}


def test_q09_digits_match_words_in_the_source() -> None:
    source = "normal çalışma ücretinin saat başına düşen miktarının yüzde elli yükseltilmesi"
    for answer in ("yüzde elli (50) yükseltilir", "%50 fazlası ödenir", "yüzde 50"):
        assert nums(answer, lenient=False) <= nums(source, lenient=True)


# --------------------------------------------------------------------------- digits


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1.000 TL", {"1000"}),  # Turkish thousands
        ("1,000 USD", {"1000"}),  # English thousands
        ("7,5 saat", {"7.5"}),  # Turkish decimal comma
        ("version 2.0", {"2"}),
        ("Madde 74", {"74"}),
        ("68. maddesine göre", {"68"}),
        ("10/9/2008 tarihli", {"10", "9", "2008"}),
        ("GV.SC-01", {"1"}),
    ],
)
def test_digits(text: str, expected: set[str]) -> None:
    assert nums(text, lenient=False) == expected


def test_citation_markers_are_not_numbers() -> None:
    assert nums("Toplam 24 haftadır [S1] ve S2 de bunu söyler.", lenient=False) == {"24"}


# --------------------------------------------------------------------------- strict answers


def test_lone_articles_are_not_numbers_in_answers() -> None:
    assert nums("Bir yılda en fazla bir kez; one of the functions", lenient=False) == set()


def test_lone_article_counts_inside_a_longer_number() -> None:
    assert nums("bir buçuk saat", lenient=False) == {"1.5"}
    assert nums("one hundred days", lenient=False) == {"100"}


def test_turkish_words_are_not_read_in_english_answers() -> None:
    # "on" is ten in Turkish, a preposition in English.
    assert nums("Based on the three functions, on Tier 3", lenient=False) == {"3"}
    assert not looks_turkish("Based on the three functions, on Tier 3")


def test_english_words_and_compounds() -> None:
    assert nums("two hundred and seventy hours, twenty-four weeks", lenient=False) == {
        "270",
        "24",
    }
    assert nums("SIX Functions", lenient=False) == {"6"}  # no Turkish folding of "I"


def test_turkish_ordinals_count_and_suffixed_words_do_not_in_answers() -> None:
    assert nums("üçüncü fıkra", lenient=False) == {"3"}
    # A suffixed number word is not checked in an answer: missing a check is safe.
    assert nums("sermayesinin yüzde ellisine", lenient=False) == set()
    assert nums("sermayesinin yüzde ellisine", lenient=True) == {"50"}


def test_words_that_merely_start_like_numbers_are_not_numbers() -> None:
    assert nums("işçinin onayı alınır", lenient=False) == set()
    assert nums("bunların altında", lenient=False) == set()


def test_derived_numbers_are_not_in_the_source() -> None:
    # Conservative by design (ADR-0005): 8 + 16 = 24 is computed, not quoted.
    source = "doğumdan önce sekiz ve doğumdan sonra onaltı hafta"
    assert nums("Toplam 24 haftadır.", lenient=False) - nums(source, lenient=True) == {"24"}


def test_values_compare_numerically() -> None:
    assert parse_numbers("7,5", lenient=False) == parse_numbers("yedibuçuk", lenient=False)
    assert format_number(Decimal("37.50")) == "37.5"
    assert format_number(Decimal("270")) == "270"
