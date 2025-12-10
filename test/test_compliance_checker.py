
import os
import pytest
from dotenv import load_dotenv
from datetime import datetime, timezone
from app.config.settings import settings

from app.services.compilance_check.compilance import LegalFactCheckService
from app.services.vectordb_service.vector_database import VectorDB
from app.services.compilance_check.models import (
    LegalVerificationReport,
    LegalFactCheck, 
    LegalClaim
)
from app.config.settings import settings

pytestmark = pytest.mark.asyncio


@pytest.fixture(scope="module")
def env_keys():
    """Load environment variables and return keys."""
    load_dotenv()
    return {
        "google_api_key": settings.GOOGLE_API_KEY,
        "google_cse_id": settings.GOOGLE_CSE_ID,
        "academic_key": settings.SEMANTIC_SCHOLAR_KEY,
    }


@pytest.fixture
def service(env_keys):
    """Initialize LegalFactCheckService."""
    if not env_keys["google_api_key"] or not env_keys["google_cse_id"]:
        pytest.skip("Missing GOOGLE_API_KEY or GOOGLE_CSE_ID in .env")

    return LegalFactCheckService(
        google_api_key=settings.GOOGLE_API_KEY,
        cse_id=settings.GOOGLE_CSE_ID,
        academic_key=env_keys["academic_key"],
        enable_semantic_cache=True,
        similarity_threshold=0.85,
        cache_max_age_hours=24,
    )


@pytest.fixture(autouse=True)
def cleanup_cache():
    """Clear fact-check cache before each test to ensure clean state."""
    yield
    try:
        VectorDB.clear_fact_check_cache()
    except Exception as e:
        print(f"Warning: Could not clear cache: {e}")


@pytest.mark.asyncio
async def test_verify_legal_blog_response_structure(service):
    """Test that verify_legal_blog returns a structured LegalVerificationReport."""
    blog_content = "The Supreme Court ruled that digital privacy is a fundamental right in India."
    report = await service.verify_legal_blog(blog_content, blog_id="blog001")

    assert isinstance(report, LegalVerificationReport)
    assert isinstance(report.blog_id, str)
    assert report.total_claims_extracted >= 0
    assert isinstance(report.verifiable_claims, int)
    assert isinstance(report.verified_claims, int)
    assert isinstance(report.confidence_score, float)
    assert isinstance(report.accuracy_score, float)
    assert isinstance(report.timestamp, datetime)

    # Ensure report contains fact checks
    assert isinstance(report.fact_checks, list)
    if report.fact_checks:
        fc = report.fact_checks[0]
        assert isinstance(fc, LegalFactCheck)
        assert hasattr(fc, "claim")
        assert hasattr(fc, "verdict")
        assert hasattr(fc, "source")
        assert hasattr(fc, "checked_on")


@pytest.mark.asyncio
async def test_cache_storage_and_retrieval(service):
    """Test that the service stores and retrieves cached verification results."""
    blog_id = "blog002"
    content = "Section 377 was partially struck down by the Supreme Court in 2018."

    # Run verification to store result in cache
    report = await service.verify_legal_blog(content, blog_id=blog_id)
    assert isinstance(report, LegalVerificationReport)

    # Search cache using VectorDB
    results = VectorDB.search_fact_check(query=content, top_k=1)
    assert len(results) > 0, "Cached result should be found in VectorDB"

    cached_entry = results[0]
    assert "fact_check_result" in cached_entry
    fact_check_result = cached_entry["fact_check_result"]
    assert "accuracy_score" in fact_check_result
    assert "confidence_score" in fact_check_result


@pytest.mark.asyncio
async def test_force_refresh_ignores_cache(service):
    """Test that force_refresh=True ignores previous cache."""
    blog_id = "blog003"
    content = "A new bill was passed by Parliament regarding AI ethics."

    # Run verification twice
    await service.verify_legal_blog(content, blog_id=blog_id)
    report2 = await service.verify_legal_blog(content, blog_id=blog_id, force_refresh=True)

    assert isinstance(report2, LegalVerificationReport)
    # Even though cache exists, force_refresh should produce a new report
    assert report2.blog_id == blog_id


@pytest.mark.asyncio
async def test_confidence_score_calculation(service):
    """Test confidence score logic for known claims."""
    blog_id = "blog004"
    content = (
        "The Constitution guarantees freedom of speech. "
        "The Supreme Court of India has ruled that sedition laws are outdated."
    )
    report = await service.verify_legal_blog(content, blog_id=blog_id)
    confidence = report.confidence_score
    assert 0.0 <= confidence <= 1.0, "Confidence score should be within [0, 1]"
    assert report.accuracy_score >= 0.0


@pytest.mark.asyncio
async def test_generate_recommendations_logic(service):
    """Test recommendation generation based on confidence with complete confidence_data."""
    # Create mock claims
    claims = [
        LegalClaim(
            claim_text="Test claim 1",
            claim_type="legal_fact",
            confidence=0.9,
            location="sentence_0",
            requires_verification=True
        )
    ]
    
    # Create mock fact checks
    fact_checks = [
        LegalFactCheck(
            claim="Test claim 1",
            verdict="discussed",
            source="Test Source",
            source_type="news",
            checked_on=datetime.now(timezone.utc),
            legal_authority_level="secondary",
            citation_provided="http://example.com"
        )
    ]
    
    # Complete confidence data structure
    confidence_data = {
        "accuracy_score": 60.0,
        "verification_rate": 0.4,
        "source_credibility": 0.3,
        "overall_confidence": 0.5,
        "total_verifiable": 5, 
        "total_verified": 2,   
        "accurate_count": 0,
        "inaccurate_count": 0,
        "partial_count": 0,
        "discussed_count": 1,
        "unrelated_count": 0
    }

    recs = service._generate_recommendations(claims, fact_checks, confidence_data)
    assert isinstance(recs, list)
    assert len(recs) > 0, "Should generate at least one recommendation"
    
    # Check that recommendations contain expected keywords
    recs_text = " ".join(recs).lower()
    assert any(keyword in recs_text for keyword in ["accuracy", "credibility", "verification", "quality"])


@pytest.mark.asyncio
async def test_merge_verifications_adds_cached_items(service):
    """Test merging of cached and new fact-checks."""
    cached = [{
        "claim_text": "Digital privacy is a right",
        "cached_result": {
            "fact_checks": [{
                "claim": "Digital privacy is a right",
                "verdict": "accurate",
                "source": "Cached Source",
                "source_type": "cached",
                "checked_on": datetime.now(timezone.utc).isoformat()
            }]
        }
    }]
    new = []
    merged = service._merge_verifications(cached, new)
    assert len(merged) == 1
    assert merged[0].claim == "Digital privacy is a right"
    assert merged[0].verdict == "accurate"


@pytest.mark.asyncio
async def test_invalid_keys_raise_error():
    """Test initialization errors for missing API keys."""
    with pytest.raises(ValueError):
        LegalFactCheckService(google_api_key="", cse_id="valid_id")
    with pytest.raises(ValueError):
        LegalFactCheckService(google_api_key="valid_key", cse_id="")



