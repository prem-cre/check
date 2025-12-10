import pytest
from app.services.spell_checker.spell_checker import EnhancedSpellChecker, load_symspell


@pytest.fixture(scope="module")
def spell_checker():
    """Fixture to initialize the spell checker for all tests."""
    sym_spell = load_symspell()
    return EnhancedSpellChecker(sym_spell)


def test_correct_word_detection(spell_checker):
    result = spell_checker.check_word("sentnce")
    assert result["word"] == "sentnce"
    assert result["has_error"] is True
    assert "sentence" in result["suggestions"]


def test_gibberish_word(spell_checker):
    result = spell_checker.check_word("hirchy")
    assert result["word"] == "hirchy"
    assert result["has_error"] is True
    assert len(result["suggestions"]) >= 1  # Should give at least some suggestion


def test_no_error_word(spell_checker):
    result = spell_checker.check_word("document")
    assert result["word"] == "document"
    assert result["has_error"] is False
    assert result["suggestions"] == []


def test_empty_input(spell_checker):
    result = spell_checker.check_text("")
    assert result["errors"] == []
    assert result["total_errors"] == 0


