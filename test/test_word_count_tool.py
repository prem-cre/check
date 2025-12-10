import pytest
from app.services.wordcount.workspace_word_count import sanitize_input, get_word_count, validate_count, process_word_count  # Replace with your module name


@pytest.mark.parametrize(
    "input_text, expected_word_count",
    [
        ("This is a test.", 4),
        ("Can't won't it's.", 3),  # contractions
        ("U.S.C. § 404(a)", 3),    # legal terms
        ("", 0),                   # empty string
        ("123 456 seven", 3),      # numbers and words
        ("<p>Hello <b>world</b></p>", 2),  # HTML input
    ]
)
def test_get_word_count(input_text, expected_word_count):
    assert get_word_count(input_text) == expected_word_count


@pytest.mark.parametrize(
    "word_count, expected_status",
    [
        (0, "Violation"),
        (100, "Violation"),
        (500, "Compliant"),
        (10000, "Compliant"),
        (10001, "Violation"),
    ]
)
def test_validate_count(word_count, expected_status):
    result = validate_count(word_count, "")
    assert result["violation_status"] == expected_status
    assert result["thresholds"]["min"] == 500
    assert result["thresholds"]["max"] == 10000
    assert isinstance(result["secondary_alerts"], list)


def test_sanitize_input_removes_html():
    html_text = "<p>Hello <b>world</b></p>"
    clean_text = sanitize_input(html_text)
    assert clean_text == "Hello world"


def test_sanitize_input_removes_markdown():
    md_text = "**bold** *italic* `code`"
    clean_text = sanitize_input(md_text)
    assert clean_text == "bold italic code"


def test_process_word_count_structure():
    text = "This is a test document with some words."
    result = process_word_count(text)
    assert "tool_id" in result
    assert result["tool_id"] == "TOOL_001"
    assert "word_count" in result
    assert result["word_count"] == get_word_count(text)
    assert "violation_status" in result
    assert "thresholds" in result
    assert "processing_time" in result
    assert "timestamp" in result
