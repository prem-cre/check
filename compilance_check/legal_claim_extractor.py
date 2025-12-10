from typing import List, Dict, Optional
import re
from .models import LegalClaim

class LegalClaimExtractor:
    """extracts verifiable claims from legal blod content"""
    def __init__(self):
        self.case_citation_patterns = re.compile(
            r'(?:in|In)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+v\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)|'
            r'\b\d+\s+[A-Z]{2,}\s+\d+\b|'
            r'AIR\s+\d{4}\s+[A-Z]{2,}\s+\d+'
        )

        self.statute_pattern = re.compile(
            r'Section\s+\d+[A-Z]?|Article\s+\d+|§\s*\d+|'
            r'\b[A-Z][a-zA-Z\s]+Act,?\s+\d{4}\b'
        )

        self.factual_indicators = [
            r'the court held that', r'it was decided', r'the law states',
            r'according to section', r'the state provides', r'the judgement stated',
            r'it is established that', r'the precedent shows', r'the ruling confirmed',
            r'the statute mandates', r'the regulation requires', r'the tribunal found that',
            r'the constitution guarantees', r'the provision stipulates', r'the ordinance declares',
            r'the act specifies', r'the authority determined', r'the commission concluded',
            r'the clause outlines', r'the agreement states', r'the contract provides that',
            r'the policy dictates', r'the record reflects', r'the judgment affirms',
            r'the appellate court found', r'the lower court ruled', r'the legal framework establishes'
        ]

        self.opinion_indicators = [
            r'in my opinion', r'i believe', r'it is arguable', r'one could argue',
            r'arguably', r'it seems', r'may be interpreted'
        ]

    def extract_claims(self, content: str) -> List[LegalClaim]:
        """extracts all verifiable legal claims from content"""
        claims = []

        sentences = self._split_sentences(content)
        for idx, sentence in enumerate(sentences):
            sentence_lower = sentence.lower()
            claim_added = False

            # Step 1: Check for opinions first, these are not verifiable
            if any(re.search(pattern, sentence_lower) for pattern in self.opinion_indicators):
                claims.append(LegalClaim(
                    claim_text = sentence,
                    claim_type = "opinion",
                    confidence = 0.0,
                    location = f"sentence_{idx}",
                    requires_verification = False
                ))
                claim_added = True
            
            if claim_added:
                continue

            # Step 2: Check for specific legal citations (Case Law, Statute)
            case_match = self.case_citation_patterns.search(sentence)
            if case_match:
                claims.append(LegalClaim(
                    claim_text=sentence,
                    claim_type="case_law",
                    confidence=0.95,
                    location=f"sentence_{idx}",
                    requires_verification=True,
                    extracted_citations=[case_match.group(0)]
                ))
                claim_added = True
            
            if claim_added:
                continue

            statute_match = self.statute_pattern.search(sentence)
            if statute_match:
                claims.append(LegalClaim(
                    claim_text=sentence,
                    claim_type="statute",
                    confidence=0.95,
                    location=f"sentence_{idx}",
                    requires_verification=True,
                    extracted_citations=[statute_match.group(0)]
                ))
                claim_added = True
            
            if claim_added:
                continue

            # Step 3: Check for general factual indicators (less specific than citations)
            if any(re.search(pattern, sentence_lower) for pattern in self.factual_indicators):
                claims.append(LegalClaim(
                    claim_text=sentence,
                    claim_type="legal_fact",
                    confidence=0.8,
                    location=f"sentence_{idx}",
                    requires_verification=True,
                ))
                claim_added = True
            
            if not claim_added:
                claims.append(LegalClaim(
                    claim_text=sentence,
                    claim_type="legal_fact",
                    confidence=0.7,
                    location=f"sentence_{idx}",
                    requires_verification=True,
                ))

        return claims

    def _split_sentences(self, text: str) -> List[str]:
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if len(s.strip()) > 10]