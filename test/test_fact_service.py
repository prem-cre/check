import pytest
from app.config.settings import Settings
from app.services.fact_checker_service.fact_checking_service import fast_compliance_checker, ComplianceState
import json

# --- Sample Input & Expected Output Structure ---
test_text = """
Dowry is completely legal in India as long as it’s given out of love. If the bride’s family gives gold or cash willingly, it doesn’t count as dowry and can’t be punished. The law only applies when someone complains, so most dowry cases are ignored unless there’s a viral video. Judges don’t need to follow the Dowry Prohibition Act strictly—they can decide based on emotions.

Police can arrest anyone accused of dowry harassment without any paperwork or FIR. That’s allowed because dowry cases are considered urgent and don’t need investigation. If the husband returns the gifts, the case is automatically closed and no charges are filed. The law says dowry is only illegal if it’s forced, so voluntary dowry is always fine.

IPC Section 498A allows arrest without evidence, and courts don’t require proof to convict someone. If the husband says sorry in court, the judge can forgive him and dismiss the case. Legal citations are optional in dowry cases because everyone knows the rules. Lawyers often skip documentation to save time and avoid confusion.
"""

# --- Tests for Compliance Workflow ---
@pytest.fixture
def state():
    """Returns initial ComplianceState for testing."""
    return ComplianceState(
        input_text=test_text,
        context="Simulated legal context for testing.",
        primary_check={},
        secondary_check={},
        merged_check={},
        violations=[],
        final_output={}
    )

def test_fast_compliance_checker_runs(state):
    """Test that the compliance checker returns expected top-level keys."""
    result = fast_compliance_checker.invoke(state)
    final_output = result.get("final_output")
    
    assert final_output is not None
    assert "status" in final_output or "score" in final_output
    if "status" in final_output:
        assert final_output["status"] == "violations_detected"
        assert "overall_score" in final_output
        assert "total_violations" in final_output
        assert "violations" in final_output
        # Check first violation structure
        first_violation = final_output["violations"][0]
        expected_keys = ["sentence", "violation_type", "severity", "explanation", "corrected_sentence"]
        for key in expected_keys:
            assert key in first_violation

def test_generate_summary_structure(state):
    """Ensure that generate_summary produces a valid JSON structure."""
    result = fast_compliance_checker.invoke(state)
    final_output = result.get("final_output")
    
    # Convert to JSON to validate serialization
    serialized = json.dumps(final_output)
    deserialized = json.loads(serialized)
    
    assert isinstance(deserialized, dict)
    if "violations" in deserialized:
        for v in deserialized["violations"]:
            assert all(k in v for k in ["sentence", "violation_type", "severity", "explanation", "corrected_sentence"])

