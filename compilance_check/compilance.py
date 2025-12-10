import logging
import re
import os
from datetime import datetime, timezone
from contextlib import AsyncExitStack
from typing import List, Dict, Optional, Any
from pydantic import BaseModel, HttpUrl, Field
from dotenv import load_dotenv

from app.integrations.fact_checking_clients import (
    GoogleFactCheckClient,
    GoogleCustomSearchClient,
    SemanticScholarClient
)
from .models import FactCheck, NewsArticle, AcademicReference, LegalClaim, LegalFactCheck, LegalVerificationReport
from .legal_claim_extractor import LegalClaimExtractor
from app.services.vectordb_service.vector_database import VectorDB

logger = logging.getLogger(__name__)


class LegalFactCheckService:
    def __init__(
            self,
            google_api_key: str,
            cse_id: str,
            academic_key: Optional[str] = None,
            enable_semantic_cache: bool = True,
            similarity_threshold: float = 0.85,
            cache_max_age_hours: int = 24,
    ):

        # validation
        if not google_api_key or not google_api_key.strip():
            raise ValueError("Google API key is required.")
        if not cse_id or not cse_id.strip():
            raise ValueError("Google Custom Search Engine ID (CSE ID) is required.")

        self.fact_check_client = GoogleFactCheckClient(google_api_key)
        self.news_client = GoogleCustomSearchClient(google_api_key, cse_id)
        self.academic_client = None

        if academic_key and academic_key.strip():
            try:
                self.academic_client = SemanticScholarClient(academic_key)
                logger.info("SemanticScholarClient initialized.")
            except Exception as e:
                logger.warning(f"Failed to initialize SemanticScholarClient: {e}. Academic searches will be skipped.")
        else:
            logger.info("No Semantic Scholar API key provided. Academic searches will be skipped.")

        self.claim_extractor = LegalClaimExtractor()
        self.vector_db = VectorDB
        self.enable_semantic_cache = enable_semantic_cache
        self.similarity_threshold = similarity_threshold
        self.cache_max_age_hours = cache_max_age_hours

        logger.info(
            f"LegalFactCheckService initialized - "
            f"Cache: {enable_semantic_cache}, Threshold: {similarity_threshold}"
        )

    async def verify_legal_blog(
        self,
        blog_content: str,
        blog_id: str,
        language: str = "en",
        force_refresh: bool = False
    ) -> LegalVerificationReport:
        logger.info(f"Starting legal blog verification: {blog_id}")
        start_time = datetime.now(timezone.utc)

        # STEP 1: Content Analysis - Fact Extraction
        logger.info("Step 1: Extracting legal claims from content...")
        extracted_claims = self.claim_extractor.extract_claims(blog_content)

        verifiable_claims = [c for c in extracted_claims if c.requires_verification]

        # STEP 2: RAG Retrieval (Check cache for similar verifications)
        cached_verifications = []
        if not force_refresh and self.enable_semantic_cache:
            logger.info("Step 2: Checking cache for similar verifications...")
            cached_verifications = await self._retrieve_cached_verifications(
                verifiable_claims
            )
            logger.info(f"Found {len(cached_verifications)} cached verifications")

        # STEP 3: External API Verification for uncached claims
        logger.info("Step 3: Verifying claims via external APIs...")
        fact_checks = []
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(self.fact_check_client)
            await stack.enter_async_context(self.news_client)
            if self.academic_client:
                await stack.enter_async_context(self.academic_client)

            for claim in verifiable_claims:
                if any(cv.get('claim_text') == claim.claim_text for cv in cached_verifications):
                    logger.debug(f"Claim '{claim.claim_text[:50]}...' already covered by cache. Skipping API verification.")
                    continue

                verification_results_for_claim = await self._verify_single_claim(
                    claim, language
                )
                fact_checks.extend(verification_results_for_claim)
        # merge cached + new data
        all_fact_checks = self._merge_verifications(cached_verifications, fact_checks)

        # STEP 4: AI Assessment (using LLM for complex legal reasoning)
        logger.info("Step 4: AI assessment of legal claims...")
        # Placeholder for actual AI assessment logic
        assessed_checks = await self._ai_assessment(
            verifiable_claims, all_fact_checks
        )

        # STEP 5: Confidence Scoring
        logger.info("Step 5: Calculating confidence scores...")
        confidence_data = self._calculate_legal_confidence(
            extracted_claims, assessed_checks
        )

        # STEP 6: Source Validation (rank by legal authority)
        logger.info("Step 6: Validating and ranking sources...")
        validated_checks = self._validate_and_rank_sources(assessed_checks)

        # STEP 7: Generate Verification Report
        logger.info("Step 7: Generating verification report...")
        report = self._generate_verification_report(
            blog_id = blog_id,
            extracted_claims=extracted_claims,
            verifiable_claims=verifiable_claims,
            fact_checks=validated_checks,
            confidence_data=confidence_data,
            start_time=start_time
        )

        # store in cache
        if self.enable_semantic_cache:
            self._cache_verification_results(blog_content, report)
        logger.info(f"Verification complete: Accuracy={report.accuracy_score:.1f}%")
        return report

    # RAG retrieval
    async def _retrieve_cached_verifications(self, claims: List[LegalClaim]) -> List[Dict[str, Any]]:
        cached = []

        for claim in claims:
            try:
                results = self.vector_db.search_fact_check(
                    query = claim.claim_text,
                    top_k=1,
                    similarity_threshold=self.similarity_threshold,
                    max_age_hours=self.cache_max_age_hours
                )

                if results:
                    best_match = results[0]
                    cached.append({
                        'claim_text': claim.claim_text,
                        'cached_result': best_match.get('fact_check_result', {}),
                        'similarity': best_match.get('similarity_score', 0.0)
                    })
            except Exception as e:
                logger.error(f"Cache Retrieval error for claim '{claim.claim_text[:50]}...': {e}")
        return cached

    # external api verification
    async def _verify_single_claim(self, claim: LegalClaim, language: str) -> List[LegalFactCheck]:
            fact_checks = []
            query = self._build_verification_query(claim)

            # Google Fact Check
            try:
                fc_results = await self.fact_check_client.search(query, language)
                logger.debug(f"Google Fact Check raw response: {fc_results}")
                
                # Handle response structure - check if 'claims' exists
                claims_data = fc_results.get("claims", [])
                if claims_data:
                    for claim_data in claims_data:
                        for review in claim_data.get("claimReview", []):
                            fact_checks.append(LegalFactCheck(
                                claim=claim.claim_text,
                                verdict=self._normalize_verdict(review.get("textualRating", "")),
                                source=review.get("publisher", {}).get("name", "Unknown"),
                                source_type="fact_check_database",
                                checked_on=datetime.now(timezone.utc),
                                legal_authority_level="secondary",
                                citation_provided=review.get("url")
                            ))
                    logger.info(f"Found {len(fact_checks)} fact-check results")
                else:
                    logger.info("No fact-check results found for this query")
                    
            except Exception as e:
                logger.error(f"Google Fact Check API error for claim '{claim.claim_text[:50]}...': {e}")

            # Google Custom Search (News Articles)
            try:
                news_results = await self.news_client.search(query, num_results=5)
                logger.debug(f"Google Custom Search found {len(news_results.get('items', []))} results")
                
                items = news_results.get("items", [])
                for item in items:
                    source_name = item.get("displayLink", "Unknown Source")
                    title = item.get("title", "")
                    snippet = item.get("snippet", "")
                    
                    # Analyze content to determine verdict
                    verdict = self._analyze_search_result(
                        claim.claim_text, 
                        title, 
                        snippet,
                        source_name
                    )
                    
                    # Determine authority level based on source
                    authority = self._determine_authority_level(source_name, item.get("link", ""))
                    
                    fact_checks.append(LegalFactCheck(
                        claim=claim.claim_text,
                        verdict=verdict,
                        source=source_name,
                        source_type=self._classify_source_type(source_name),
                        checked_on=datetime.now(timezone.utc),
                        legal_authority_level=authority,
                        citation_provided=item.get("link")
                    ))
                    
                logger.info(f"Found {len(items)} search results with analysis")
                    
            except Exception as e:
                logger.error(f"News API error: {e}")

            # Academic Sources (Semantic Scholar) - Only if client is initialized
            if self.academic_client:
                try:
                    academic_results = await self.academic_client.search(query, limit=3)
                    for paper in academic_results.get("data", []):
                        fact_checks.append(LegalFactCheck(
                            claim=claim.claim_text,
                            verdict="discussed_in_literature",
                            source=paper.get("title", "Unknown Paper"),
                            source_type="academic",
                            checked_on=datetime.now(timezone.utc),
                            legal_authority_level="secondary",
                            citation_provided=paper.get("url")
                        ))
                except Exception as e:
                    logger.error(f"Semantic Scholar API error for claim '{claim.claim_text[:50]}...': {e}")
            else:
                logger.debug(f"Academic client not initialized, skipping academic search for claim '{claim.claim_text[:50]}...'")

            if not fact_checks:
                logger.warning(f"No verification results found for claim: {claim.claim_text[:100]}")
            
            return fact_checks

    def _build_verification_query(self, claim: LegalClaim) -> str:
        """Build optimized search query based on claim type"""
        if claim.claim_type == "case_law" and claim.extracted_citations:
            query = f"{claim.extracted_citations[0]} legal case India"
        elif claim.claim_type == "statute" and claim.extracted_citations:
            # Clean up the citation for better search
            citation = claim.extracted_citations[0]
            query = f"{citation} India law"
        else:
            # For general legal facts, extract key terms
            claim_text = claim.claim_text[:200]
            
            # Try to extract the main subject
            keywords = self._extract_keywords(claim_text)
            if keywords:
                query = f"{keywords} India law fact check"
            else:
                query = claim_text
        
        logger.debug(f"Built query: {query}")
        return query
    
    def _extract_keywords(self, text: str) -> str:
        """Extract key legal terms from claim text for better search queries"""
        # Common legal keywords to look for
        legal_terms = ['dowry', 'arrest', 'evidence', 'court', 'conviction', 'harassment', 
                    'IPC', 'section', 'act', 'law', 'judge', 'police', 'case', 'death']
        
        text_lower = text.lower()
        found_terms = [term for term in legal_terms if term in text_lower]
        
        if found_terms:
            # Return top 3 most relevant terms
            return ' '.join(found_terms[:3])
        
        # Fallback: extract first few meaningful words
        words = text.split()[:8]
        return ' '.join(words)

    def _normalize_verdict(self, verdict: str) -> str:
        verdict_lower = verdict.lower()
        if any(word in verdict_lower for word in ['true', 'correct', 'accurate']):
            return "accurate"
        elif any(word in verdict_lower for word in ['false', 'incorrect', 'wrong']):
            return "inaccurate"
        elif any(word in verdict_lower for word in ['partial', 'mixture', 'mostly']):
            return "partially_accurate"
        else:
            return "unverifiable"

    # optional - step-4: AI asessment
    async def _ai_assessment(self, claims: List[LegalClaim],fact_checks: List[LegalFactCheck]) -> List[LegalFactCheck]:
        # Placeholder for now, simply returns the input fact_checks, an LLM would process claims and fact_checks to refine verdicts.
        logger.debug("AI Assessment step: Currently a passthrough, no LLM integration yet.")
        return fact_checks
    
    def _analyze_search_result(self, claim_text: str, title: str, snippet: str, source: str) -> str:
        """
        Analyze search result to determine if it supports, refutes, or discusses the claim.
        Uses context-aware patterns to avoid false positives.
        """
        combined_text = (title + " " + snippet).lower()
        claim_lower = claim_text.lower()
        
        # Extract key terms from the claim
        claim_keywords = self._extract_claim_keywords(claim_lower)
        
        # Check if the result is actually about the claim topic
        keywords_present = sum(1 for kw in claim_keywords if kw in combined_text)
        if keywords_present < 2:  # Need at least 2 keywords to be relevant
            return "unrelated"
        
        # REFUTATION PATTERNS - Check if the source is saying the claim is FALSE
        refutation_patterns = [
            # Explicit fact-check language
            r'claim\s+is\s+false',
            r'claim\s+is\s+incorrect',
            r'claim\s+is\s+misleading',
            r'this\s+is\s+false',
            r'this\s+is\s+incorrect',
            r'this\s+is\s+not\s+true',
            r'misinformation',
            r'disinformation',
            r'debunked',
            r'myth',
            r'fake\s+news',
            
            # Legal context refutations
            r'dowry\s+is\s+illegal',
            r'dowry\s+is\s+prohibited',
            r'dowry\s+is\s+banned',
            r'cannot\s+arrest\s+without',
            r'requires?\s+evidence',
            r'requires?\s+(?:an?\s+)?FIR',
            r'cannot\s+convict\s+without\s+(?:proof|evidence)',
            r'must\s+have\s+evidence',
            r'not\s+automatically\s+closed',
            r'not\s+legal',
            r'illegal\s+under',
        ]
        
        # SUPPORT PATTERNS - Check if source confirms the claim
        support_patterns = [
            r'claim\s+is\s+true',
            r'claim\s+is\s+correct',
            r'claim\s+is\s+accurate',
            r'this\s+is\s+true',
            r'this\s+is\s+correct',
            r'confirmed',
            r'verified\s+as\s+true',
        ]
        
        # PARTIAL/NUANCED PATTERNS
        partial_patterns = [
            r'partially\s+(?:true|correct|accurate)',
            r'somewhat\s+(?:true|correct)',
            r'depends\s+on',
            r'in\s+some\s+cases',
            r'under\s+certain\s+conditions',
            r'with\s+exceptions',
            r'not\s+always',
            r'sometimes',
            r'may\s+be',
            r'can\s+be\s+(?:but|however)',
            r'complex\s+issue',
            r'nuanced',
        ]
        
        # Count pattern matches
        refutation_count = sum(1 for pattern in refutation_patterns if re.search(pattern, combined_text))
        support_count = sum(1 for pattern in support_patterns if re.search(pattern, combined_text))
        partial_count = sum(1 for pattern in partial_patterns if re.search(pattern, combined_text))
        
        # Special handling for fact-checking sources
        is_factcheck_source = any(x in source.lower() for x in [
            'factcheck', 'snopes', 'politifact', 'afp', 'fact-check'
        ])
        
        if is_factcheck_source:
            # Fact-check sites: if they mention the claim, they're likely debunking it unless they explicitly say it's true
            if support_count > 0:
                return "accurate"
            elif refutation_count > 0:
                return "inaccurate"
            else:
                # Fact-check site discussing but not verdict - probably debunking
                return "inaccurate" if 'false' in combined_text or 'incorrect' in combined_text else "discussed"
        
        # Decision logic for non-fact-check sources
        if refutation_count >= 2:  # Strong refutation
            return "inaccurate"
        elif support_count >= 2:  # Strong support
            return "accurate"
        elif refutation_count > support_count:
            return "inaccurate"
        elif support_count > refutation_count:
            return "accurate"
        elif partial_count > 0:
            return "partially_accurate"
        else:
            return "discussed"
    
    def _extract_claim_keywords(self, claim_text: str) -> List[str]:
        """Extract key terms from claim, focusing on nouns and key legal terms"""
        # Enhanced stop words
        stop_words = {
            'the', 'is', 'are', 'can', 'cannot', 'must', 'in', 'of', 'to', 
            'and', 'or', 'if', 'that', 'it', 'as', 'for', 'with', 'on', 'at',
            'be', 'by', 'from', 'not', 'this', 'will', 'but', 'all', 'any',
            'has', 'have', 'had', 'do', 'does', 'did', 'so', 'because', 'when',
            'where', 'who', 'which', 'what', 'there', 'their', 'they', 'them'
        }
        
        # Important legal terms to always include
        important_terms = {
            'dowry', 'arrest', 'evidence', 'court', 'police', 'fir', 'ipc',
            'section', 'conviction', 'harassment', 'case', 'legal', 'illegal',
            'law', 'judge', 'punishment', 'charges', 'gifts', 'husband', 'wife',
            'marriage', 'cruelty', 'statute', 'act', 'constitutional'
        }
        
        # Clean and split text
        words = re.findall(r'\b\w+\b', claim_text.lower())
        keywords = []
        for word in words:
            if word in important_terms:
                keywords.append(word)

        for word in words:
            if len(word) > 3 and word not in stop_words and word not in keywords:
                keywords.append(word)
        return keywords[:7]
    
    def _determine_authority_level(self, source_name: str, url: str) -> str:
        """Enhanced authority determination with better pattern matching"""
        source_lower = source_name.lower()
        url_lower = url.lower()
        combined = source_lower + " " + url_lower
        
        # Supreme Court sources
        if any(x in combined for x in [
            'sci.gov.in', 'supremecourt', 'supreme court of india', 'sci.nic.in'
        ]):
            return "supreme_court"
        
        # High Court sources
        if any(x in combined for x in [
            'highcourt', 'hc.nic.in', 'high court', 'delhihighcourt', 'bombayhighcourt'
        ]):
            return "high_court"
        
        # Primary Legal Sources - Official government legal sites
        if any(x in combined for x in [
            'indiacode.nic.in', 'legislative.gov.in', 'mha.gov.in', 'lawmin.gov.in'
        ]):
            return "statute"
        
        # Legal databases and authoritative law sites
        if any(x in combined for x in [
            'indiankanoon', 'manupatra', 'scconline', 'legalbites',
            'lawctopus', 'barandbench', 'livelaw', 'latestlaws',
            'vakilno1', 'lawyersclubindia', 'legal service india'
        ]):
            return "legal_database"
        
        # Academic and research institutions
        if any(x in combined for x in [
            '.edu', 'academia', 'ssrn', 'jstor', 'scholar', 'university',
            'researchgate', 'columbia.edu', 'oxford', 'cambridge'
        ]):
            return "academic"
        
        # Reputable news sources
        reputable_news = [
            'thehindu', 'indianexpress', 'ndtv', 'firstpost', 
            'scroll', 'wire', 'print', 'livemint', 'business-standard'
        ]
        if any(x in source_lower for x in reputable_news):
            return "news_reputable"
        
        # Other government sites
        if '.gov.in' in combined or 'nic.in' in combined:
            return "statute"
        
        # Default to secondary
        return "secondary"
    
    def _classify_source_type(self, source_name: str) -> str:
        """Enhanced source type classification"""
        source_lower = source_name.lower()
        
        # Official legal sources
        if any(x in source_lower for x in [
            'court', '.gov.in', 'nic.in', 'indiacode', 'legislative', 'mha', 'lawmin'
        ]):
            return "legal_official"
        
        # Legal databases and professional law sites
        if any(x in source_lower for x in [
            'indiankanoon', 'manupatra', 'legal', 'law', 'vakil', 'barandbench', 'livelaw'
        ]):
            return "legal_database"
        
        # Fact-checking organizations
        if any(x in source_lower for x in [
            'factcheck', 'fact-check', 'snopes', 'politifact', 'afp.com'
        ]):
            return "fact_check"
        
        # Forums and community sites
        if any(x in source_lower for x in ['reddit', 'forum', 'quora', 'discussion']):
            return "forum"
        
        # Blogs and personal sites
        if any(x in source_lower for x in ['blog', 'medium', 'wordpress', 'blogspot']):
            return "blog"
        
        # Academic and research
        if any(x in source_lower for x in ['.edu', 'scholar', 'academia', 'research', 'university']):
            return "academic"
        
        # News sources
        if any(x in source_lower for x in [
            'news', 'times', 'post', 'express', 'hindu', 'ndtv', 'wire', 'scroll', 'print'
        ]):
            return "news"
        
        # Default
        return "news"


    def _calculate_legal_confidence(self, all_claims: List[LegalClaim], fact_checks: List[LegalFactCheck]) -> Dict[str, Any]:
        """Enhanced confidence calculation with corrected scoring"""
        
        verifiable = [c for c in all_claims if c.requires_verification]
        verified = len(fact_checks)
        
        if verified == 0:
            return {
                "overall_confidence": 0.0,
                "accuracy_score": 0.0,
                "verification_rate": 0.0,
                "source_credibility": 0.0,
                "total_verifiable": len(verifiable),
                "total_verified": 0,
                "accurate_count": 0,
                "inaccurate_count": 0,
                "partial_count": 0,
                "discussed_count": 0
            }
        
        # Count verdicts
        accurate_checks = len([fc for fc in fact_checks if fc.verdict == "accurate"])
        inaccurate_checks = len([fc for fc in fact_checks if fc.verdict == "inaccurate"])
        partial_checks = len([fc for fc in fact_checks if fc.verdict == "partially_accurate"])
        discussed_checks = len([fc for fc in fact_checks if fc.verdict == "discussed"])
        unrelated_checks = len([fc for fc in fact_checks if fc.verdict == "unrelated"])
        
        # Calculate weighted accuracy (excluding unrelated)
        relevant_checks = verified - unrelated_checks
        if relevant_checks > 0:
            weighted_score = (
                (accurate_checks * 100) + 
                (partial_checks * 50) + 
                (discussed_checks * 30) + 
                (inaccurate_checks * -20)  # Penalty for inaccurate
            ) / relevant_checks
            
            # Normalize to 0-100 range
            accuracy_score = max(0, min(100, weighted_score))
        else:
            accuracy_score = 0.0

        # Enhanced source credibility with better weights
        authority_weights = {
            "supreme_court": 1.0,
            "high_court": 0.95,
            "statute": 0.9,
            "legal_database": 0.75,
            "academic": 0.7,
            "news_reputable": 0.55,
            "secondary": 0.3
        }
        
        total_weight = sum(authority_weights.get(fc.legal_authority_level, 0.3) for fc in fact_checks)
        source_credibility = total_weight / verified if verified > 0 else 0

        # Verification rate (what % of verifiable claims got checked)
        verified_claims = len(set(fc.claim for fc in fact_checks))
        verification_rate = verified_claims / len(verifiable) if verifiable else 0

        # Overall confidence - weighted formula
        inaccuracy_penalty = inaccurate_checks / verified if verified > 0 else 0
        
        overall_confidence = (
            0.5 * (accuracy_score / 100) +   
            0.3 * source_credibility +          
            0.2 * verification_rate              
        ) * (1 - inaccuracy_penalty * 0.5)

        return {
            "overall_confidence": round(max(0, overall_confidence), 3),
            "accuracy_score": round(accuracy_score, 2),
            "verification_rate": round(verification_rate, 3),
            "source_credibility": round(source_credibility, 3),
            "total_verifiable": len(verifiable),
            "total_verified": verified,
            "accurate_count": accurate_checks,
            "inaccurate_count": inaccurate_checks,
            "partial_count": partial_checks,
            "discussed_count": discussed_checks,
            "unrelated_count": unrelated_checks
        }

    def _validate_and_rank_sources(self, fact_checks: List[LegalFactCheck]) -> List[LegalFactCheck]:
        """Enhanced ranking with more authority levels"""
        authority_order = {
            "supreme_court": 1,
            "high_court": 2,
            "statute": 3,
            "legal_database": 4,
            "academic": 5,
            "news_reputable": 6,
            "news": 7,
            "secondary": 8
        }
        
        for fc in fact_checks:
            if not fc.legal_authority_level or fc.legal_authority_level not in authority_order:
                fc.legal_authority_level = "secondary"

        return sorted(
            fact_checks,
            key=lambda fc: (
                authority_order.get(fc.legal_authority_level, 99),
                0 if fc.verdict == "inaccurate" else 1
            )
        )

    def _generate_verification_report(
        self, 
        blog_id: str, 
        extracted_claims: List[LegalClaim], 
        verifiable_claims: List[LegalClaim], 
        fact_checks: List[LegalFactCheck], 
        confidence_data: Dict[str, Any], 
        start_time: datetime
    ) -> LegalVerificationReport:
        """Enhanced report generation with better metadata"""
        
        # Claims breakdown
        breakdown = {}
        for claim in extracted_claims:
            breakdown[claim.claim_type] = breakdown.get(claim.claim_type, 0) + 1

        # Get unique verified claims
        verified_claim_texts = {fc.claim for fc in fact_checks}
        unverifiable_from_verifiable = [
            c.claim_text for c in verifiable_claims
            if c.claim_text not in verified_claim_texts
        ]

        # Generate enhanced recommendations
        recommendations = self._generate_recommendations(
            extracted_claims, fact_checks, confidence_data
        )
        
        # Limit fact checks in report (top 20 by authority)
        top_fact_checks = fact_checks[:10]

        return LegalVerificationReport(
            blog_id=blog_id,
            total_claims_extracted=len(extracted_claims),
            verifiable_claims=len(verifiable_claims),
            verified_claims=len(verified_claim_texts),
            accuracy_score=confidence_data["accuracy_score"],
            confidence_score=confidence_data["overall_confidence"],
            claims_breakdown=breakdown,
            fact_checks=top_fact_checks,
            unverifiable_claims=unverifiable_from_verifiable,
            recommendations=recommendations,
            timestamp=datetime.now(timezone.utc)
        )

    def _generate_recommendations(self, claims: List[LegalClaim], fact_checks: List[LegalFactCheck], confidence_data: Dict[str, Any]) -> List[str]:
        """Generate specific, actionable recommendations based on verification results"""
        recs = []
        
        # Get inaccurate claims for specific feedback
        inaccurate_checks = [fc for fc in fact_checks if fc.verdict == "inaccurate"]
        accurate_checks = [fc for fc in fact_checks if fc.verdict == "accurate"]
        if inaccurate_checks:
            inaccurate_count = len(set(fc.claim for fc in inaccurate_checks))
            recs.append(
                f"CRITICAL: {inaccurate_count} claim(s) marked as INACCURATE by external sources. "
                f"Review and correct these claims before publication. They may contain misinformation."
            )
            
            # List specific inaccurate claims (first 3)
            for i, fc in enumerate(list(set(fc.claim for fc in inaccurate_checks))[:3], 1):
                recs.append(
                    f"   {i}. \"{fc[:80]}...\" - Verify with authoritative legal sources"
                )
        
        # Overall accuracy concerns
        if confidence_data["accuracy_score"] < 50:
            recs.append(
                f"LOW ACCURACY ({confidence_data['accuracy_score']:.1f}%): "
                f"Content contains significant factual issues. Comprehensive review required."
            )
        elif confidence_data["accuracy_score"] < 70:
            recs.append(
                f"MODERATE ACCURACY ({confidence_data['accuracy_score']:.1f}%): "
                f"Content needs fact-checking and corrections before publishing."
            )
        
        # Verification coverage
        if confidence_data["verification_rate"] < 0.5:
            unverified = confidence_data["total_verifiable"] - confidence_data["total_verified"]
            recs.append(
                f"LIMITED VERIFICATION: Only {confidence_data['verification_rate']*100:.0f}% of claims verified. "
                f"{unverified} verifiable claims need citations or supporting evidence."
            )
        
        # Source quality concerns
        if confidence_data["source_credibility"] < 0.5:
            high_authority = len([fc for fc in fact_checks if fc.legal_authority_level in [
                "supreme_court", "high_court", "statute", "legal_database"
            ]])
            recs.append(
                f"LOW SOURCE AUTHORITY: Only {high_authority} checks from authoritative legal sources. "
                f"Add references to: Supreme Court/High Court judgments, statutory provisions, "
                f"or recognized legal databases (IndianKanoon, Manupatra, etc.)"
            )
        
        # Case law without citations
        case_claims = [c for c in claims if c.claim_type == "case_law"]
        if case_claims:
            citations_provided = any(
                fc.citation_provided and fc.legal_authority_level in ["supreme_court", "high_court", "legal_database"]
                for fc in fact_checks 
                if fc.claim in [c.claim_text for c in case_claims]
            )
            if not citations_provided:
                recs.append(
                    f"CASE LAW CITATIONS MISSING: {len(case_claims)} case law reference(s) found "
                    f"but no authoritative court citations detected. Add proper legal citations "
                    f"(e.g., AIR citations, case names, year)."
                )
        
        # Statutory claims without official sources
        statute_claims = [c for c in claims if c.claim_type == "statute"]
        if statute_claims:
            official_sources = [
                fc for fc in fact_checks 
                if fc.legal_authority_level == "statute" 
                and fc.claim in [c.claim_text for c in statute_claims]
            ]
            if not official_sources:
                recs.append(
                    f"STATUTORY REFERENCES NEED VERIFICATION: {len(statute_claims)} statutory claim(s) found. "
                    f"Link to official sources like IndiaCode.nic.in or cite specific sections with text."
                )
        
        # Too many unrelated results (search quality issue)
        if confidence_data.get("unrelated_count", 0) > len(fact_checks) * 0.4:
            recs.append(
                f"SEARCH QUALITY ISSUE: {confidence_data['unrelated_count']} of {len(fact_checks)} "
                f"search results were unrelated. Consider rephrasing claims for better verification, "
                f"or add specific legal citations to improve searchability."
            )
        
        # Positive feedback if good
        if confidence_data["accuracy_score"] >= 70 and confidence_data["source_credibility"] >= 0.6:
            recs.append(
                f"GOOD QUALITY: Content shows {confidence_data['accuracy_score']:.1f}% accuracy "
                f"with credible sources. Minor improvements may still enhance trustworthiness."
            )
        
        # If excellent quality
        if confidence_data["accuracy_score"] >= 85 and confidence_data["source_credibility"] >= 0.7 and not inaccurate_checks:
            recs.append(
                "EXCELLENT: Content meets high fact-checking standards with authoritative sources. "
                "Ready for publication."
            )
        
        # If no recommendations added yet, provide default guidance
        if not recs:
            recs.append(
                "Content verified. Consider adding more authoritative citations to strengthen claims."
            )
        
        return recs

    def _cache_verification_results(self, content: str, report: LegalVerificationReport):
        try:
            result_dict = {
                "accuracy_score": report.accuracy_score,
                "confidence_score": report.confidence_score,
                "total_claims": report.total_claims_extracted,
                "verified_claims": report.verified_claims,
                "timestamp": report.timestamp.isoformat(),
                "fact_checks": [fc.model_dump(mode='json') for fc in report.fact_checks]
            }

            self.vector_db.store_fact_check(
                content=content,
                result=result_dict,
                query=f"legal_blog_{report.blog_id}"
            )
            logger.info(f"Cached verification for blog {report.blog_id}")
        except Exception as e:
            logger.error(f"Cache storage error for blog {report.blog_id}: {e}")

    def _merge_verifications(self, cached: List[Dict[str, Any]], new: List[LegalFactCheck]) -> List[LegalFactCheck]:
        merged = list(new)
        seen_claims = {fc.claim.lower().strip() for fc in new}

        for cache_item in cached:
            try:
                cached_result = cache_item.get('cached_result', {})
                claim_text_from_cache_item = cache_item.get('claim_text', '')

                if claim_text_from_cache_item.lower().strip() in seen_claims:
                    logger.debug(f"Skipping cached claim (exact match already found): {claim_text_from_cache_item[:50]}...")
                    continue

                cached_fact_checks_list = cached_result.get('fact_checks', [])
                if not cached_fact_checks_list:
                    continue

                for fc_dict in cached_fact_checks_list:
                    try:
                        checked_on_str = fc_dict.get('checked_on')
                        checked_on = datetime.now(timezone.utc)
                        if isinstance(checked_on_str, str):
                            try:
                                checked_on = datetime.fromisoformat(checked_on_str.replace('Z', '+00:00'))
                            except (ValueError, AttributeError):
                                pass
                        elif isinstance(checked_on_str, datetime):
                            checked_on = checked_on_str.replace(tzinfo=timezone.utc) if checked_on_str.tzinfo is None else checked_on_str

                        fact_check = LegalFactCheck(
                            claim=fc_dict.get('claim') or claim_text_from_cache_item or 'Unknown claim',
                            verdict=fc_dict.get('verdict') or 'unverifiable',
                            source=fc_dict.get('source') or 'Cached Source',
                            source_type=fc_dict.get('source_type') or 'cached',
                            checked_on=checked_on,
                            legal_authority_level=fc_dict.get('legal_authority_level') or 'secondary',
                            citation_provided=fc_dict.get('citation_provided')
                        )

                        # Add to merged if not already present (case-insensitive claim text)
                        if fact_check.claim.lower().strip() not in seen_claims:
                            merged.append(fact_check)
                            seen_claims.add(fact_check.claim.lower().strip())
                        else:
                            logger.debug(f"Skipping cached fact-check for already processed claim: {fact_check.claim[:50]}...")

                    except Exception as e:
                        logger.warning(f"Failed to parse or add cached fact-check from fc_dict: {e}")
                        continue

            except Exception as e:
                logger.error(f"Error processing cached item from cache_item: {e}")
                continue

        logger.info(
            f"Merged verifications: {len(new)} new + {len(merged) - len(new)} cached = {len(merged)} total"
        )
        return merged