import pytest
from app.services.sentence_count.sentence_word_count import (
    sanitize_input,
    hybrid_sentence_segmentation,
    word_tokenize_sentence,
    analyze_sentence_complexity,
    validate_sentences,
    process_sentence_length
)

SAMPLE_TEXT = """
This is a short sentence. Here's a longer one that explains the legal context under U.S.C. § 404(a),
where the court held that the plaintiff cannot proceed without evidence, and moreover, the defense argued extensively.
"""

def test_sanitize_input_html():
    html_text = "<p>Hello <b>world</b></p>"
    clean_text = sanitize_input(html_text)
    assert clean_text == "Hello world"

def test_sanitize_input_markdown():
    md_text = "**bold** *italic* `code`"
    clean_text = sanitize_input(md_text)
    assert clean_text == "bold italic code"

def test_hybrid_sentence_segmentation_returns_list():
    sentences = hybrid_sentence_segmentation(SAMPLE_TEXT)
    assert isinstance(sentences, list)
    assert all(isinstance(s, str) for s in sentences)
    assert len(sentences) > 0

def test_word_tokenize_sentence_lowercase():
    sentence = "Hello World, this is 2025!"
    tokens = word_tokenize_sentence(sentence)
    assert all(isinstance(t, str) for t in tokens)
    assert all(t.islower() for t in tokens)

def test_analyze_sentence_complexity_simple_sentence():
    sentence = "This is a short sentence."
    analysis = analyze_sentence_complexity(sentence)
    assert analysis["word_count"] == 5
    assert analysis["run_on"] is False
    assert analysis["complex_compound"] is False
    assert analysis["conjunctions"] == 0

def test_analyze_sentence_complexity_complex_sentence():
    sentence = "This is a long, complex sentence with many clauses, and it might run on."
    analysis = analyze_sentence_complexity(sentence)
    assert analysis["word_count"] > 10
    assert analysis["conjunctions"] >= 1

def test_validate_sentences_detection():
    sentences = hybrid_sentence_segmentation(SAMPLE_TEXT)
    violation_status, violations, secondary_alerts = validate_sentences(sentences)
    assert violation_status in ["Compliant", "Violation"]
    assert isinstance(violations, list)
    assert isinstance(secondary_alerts, list)

def test_process_sentence_length_output_structure():
    output = process_sentence_length(SAMPLE_TEXT)
    assert "total_sentences" in output
    assert "violation_status" in output
    assert "violations" in output
    assert "rules_triggered" in output
    assert isinstance(output["violations"], list)
    assert output["rules_triggered"] == ["WQ002"]

def test_empty_text():
    output = process_sentence_length("")
    assert output["total_sentences"] == 0
    assert output["violation_status"] == "Compliant"
    assert output["violations"] == []
