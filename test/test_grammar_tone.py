import pytest
from app.services.grammar_tone.grammar_tone import process_grammar_and_tone
from app.config.settings import settings
print("GROQ API KEY:", settings.groq_api_key)

def test_valid_input_with_errors():
    text = """
    The plaintiff don't have no solid proof. You guys are wasting everyone's time. 
    The judge told them to shut up. This ain't how we do things in court.
    """
    result = process_grammar_and_tone(text)

    assert isinstance(result, dict)
    assert result["violation_status"] == "Violation"
    assert result["total_grammar_issues"] >= 1
    assert result["total_tone_issues"] >= 1
    assert "grammar_errors" in result
    assert "tone_errors" in result
    assert result["tool_id"] == "TOOL_003"

def test_compliant_input():
    text = "The legal team reviewed all documents and presented their arguments professionally."
    result = process_grammar_and_tone(text)

    assert isinstance(result, dict)
    assert result["violation_status"] == "Compliant"
    assert result["total_grammar_issues"] == 0
    assert result["total_tone_issues"] == 0
    assert result["grammar_errors"] == []
    assert result["tone_errors"] == []

def test_empty_input():
    result = process_grammar_and_tone("")
    assert isinstance(result, dict)
    assert result["violation_status"] == "Compliant"
    assert result["grammar_errors"] == []
    assert result["tone_errors"] == []

def test_api_key_missing(monkeypatch):
    monkeypatch.setattr("app.services.grammar_tone.GROQ_API_KEY", None)
    result = process_grammar_and_tone("This is a test sentence.")
    assert "api_error" in result
    assert "GROQ_API_KEY is not set" in result["api_error"]
