from datetime import datetime
from typing import List, Optional, Dict
from pydantic import BaseModel, HttpUrl, Field


class FactCheck(BaseModel):
    claim: str
    verdict: str
    source: str
    checked_on: datetime

class NewsArticle(BaseModel):
    title: str
    url: HttpUrl
    source: str
    published: datetime

class AcademicReference(BaseModel):
    title: str
    authors: List[str]
    year: int
    url: HttpUrl

class FactCheckResponse(BaseModel):
    fact_checks: List[FactCheck]
    news: List[NewsArticle]
    academic: List[AcademicReference]


class FactCheckRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="The statement or topic to fact-check."
    )
    language: str = Field(
        default="en",
        min_length=2,
        max_length=5, # e.g., "en", "en-US"
        description="The language code (e.g., 'en') for the fact-check and news search."
    )

class LegalClaim(BaseModel):
    """extracted legal claim from blog content"""
    claim_text: str
    claim_type: str
    confidence: float
    location: str
    requires_verification: bool
    extracted_citations: List[str] = Field(default_factory=list)

class LegalFactCheck(BaseModel):
    """enhanced legal fact check with result"""
    claim: str
    verdict: str
    source: str
    source_type: str
    checked_on: datetime
    legal_authority_level: str
    citation_provided: Optional[str] = None

class LegalVerificationReport(BaseModel):
    """comphrensive legal verification report for legal blog"""
    blog_id: str
    total_claims_extracted: int
    verifiable_claims: int
    verified_claims: int
    accuracy_score: float
    confidence_score: float
    claims_breakdown: Dict[str, int]
    fact_checks: List[LegalFactCheck]
    unverifiable_claims: List[str]
    recommendations: List[str]
    timestamp: datetime