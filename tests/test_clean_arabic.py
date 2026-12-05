"""Tests for the Arabic kashida fix in step2_clean.clean_text."""

import pytest

from step2_clean import build_clean_pages, clean_text

# Text copied from a real lecture PDF (Lec1_ar.pdf, page 21), as PyMuPDF extracted it.
STRETCHED = (
    "المشرررررررررراركة المجتمعيررررررررررة (Public Engagement) "
    "هررري الركيرررزة األساسرررية لضمان نجاح المشاريع واستدامتها"
)
FIXED = (
    "المشاركة المجتمعية (Public Engagement) "
    "هي الركيزة األساسية لضمان نجاح المشاريع واستدامتها"
)


def test_stretched_words_are_repaired():
    assert clean_text(STRETCHED) == FIXED


@pytest.mark.parametrize("word", [
    "ضرر", "قرر", "مررنا", "تكرار", "الشراكة", "المرور", "ركيزة", "استمرار",
])
def test_normal_words_with_ra_are_not_touched(word):
    assert clean_text(word) == word          # at most two ر in a row is normal Arabic


def test_english_and_numbers_are_not_touched():
    text = "Error rate 0.1 for the perceptron, rrr is not Arabic"
    assert clean_text(text) == text


def test_cleaning_twice_gives_the_same_result():
    once = clean_text(STRETCHED)
    assert clean_text(once) == once


def test_original_text_is_kept_untouched():
    pages = build_clean_pages([{"page_number": 1, "text": STRETCHED}])
    assert pages[0]["original_text"] == STRETCHED
    assert pages[0]["cleaned_text"] == FIXED