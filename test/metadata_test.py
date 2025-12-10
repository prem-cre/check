import pytest
import json
from app.services.metadata_extract.metadata import process_document, apply_regex_extraction, extract_pdf_data

# ---------------- SAMPLE TEST PDF FILE PATH (use mock or sample fixture) ----------------
TEST_PDF_PATH = "tests/sample_documents/test_report.pdf"
SELECTED_DOC_TYPE = "Report"

# ---------------- EXPECTED SCHEMA FIELDS FOR REPORT ----------------
EXPECTED_FIELDS = [
    "Author", "Title", "Report type", "Report number", "Abstract", "Call number",
    "Date", "Language", "Institution", "Place", "License", "Series"
]

# ------------------- FIXTURES -------------------
@pytest.fixture
def extracted_data():
    """Extract full_text, context_text, and pages from sample PDF."""
    full_text, context_text, total_pages = extract_pdf_data(TEST_PDF_PATH)
    return {
        "full_text": full_text,
        "context_text": context_text,
        "total_pages": total_pages
    }

@pytest.fixture
def partial_metadata(extracted_data):
    """Run regex metadata extraction on sample PDF"""
    return apply_regex_extraction(extracted_data["full_text"], extracted_data["total_pages"])

# ------------------- TESTS -------------------

def test_extract_pdf_data_basic(extracted_data):
    """Verify PDF reader returns expected values."""
    assert extracted_data["full_text"] is not None
    assert len(extracted_data["full_text"]) > 0
    assert extracted_data["context_text"] is not None
    assert extracted_data["total_pages"] >= 1


def test_partial_metadata_contains_basic_fields(partial_metadata):
    """Validate that regex extraction finds basic metadata keys."""
    assert isinstance(partial_metadata, dict)
    # Pages always expected
    assert "Pages" in partial_metadata
    # At least one metadata field should exist
    assert len(partial_metadata.keys()) >= 1


def test_process_document_runs_successfully():
    """Test the end-to-end pipeline returns valid structured JSON."""
    result = process_document(TEST_PDF_PATH, SELECTED_DOC_TYPE)

    assert result is not None
    assert isinstance(result, dict)

    # Validate schema compliance
    for field in EXPECTED_FIELDS:
        assert field in result, f"Missing expected key: {field}"

    # Validate JSON serializability
    serialized = json.dumps(result)
    deserialized = json.loads(serialized)
    assert isinstance(deserialized, dict)


def test_abstract_is_mandatory_and_limited_words():
    """Ensure Abstract field respects 40-50 word rule."""
    result = process_document(TEST_PDF_PATH, SELECTED_DOC_TYPE)

    abstract = result.get("Abstract", "")
    assert abstract is not None
    word_count = len(abstract.split())
    assert 40 <= word_count <= 50, f"Abstract length requirement failed: {word_count} words"
