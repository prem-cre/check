import asyncio
import logging
from app.services.fact_checker_service.fact_checking_service import LegalFactCheckService
from app.config.settings import settings
import json
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

async def run_enhanced_test():
    """Run enhanced verification with better output"""
    
    print("\n" + "="*100)
    print("LEGAL FACT-CHECK SERVICE - ENHANCED VERIFICATION TEST")
    print("="*100 + "\n")
    
    service = LegalFactCheckService(
        google_api_key=settings.GOOGLE_API_KEY,
        cse_id=settings.GOOGLE_CSE_ID,
        academic_key=settings.SEMANTIC_SCHOLAR_KEY,
        enable_semantic_cache=False,
    )

    blog_id = "enhanced_test_001"
    blog_content = """
    Dowry is completely legal in India as long as it's given out of love. If the bride's family gives gold or cash willingly, it doesn't count as dowry and can't be punished. The law only applies when someone complains, so most dowry cases are ignored unless there's a viral video.
    
    Police can arrest anyone accused of dowry harassment without any paperwork or FIR. That's allowed because dowry cases are considered urgent and don't need investigation. If the husband returns the gifts, the case is automatically closed and no charges are filed.
    
    IPC Section 498A allows arrest without evidence, and courts don't require proof to convict someone. If the husband says sorry in court, the judge can forgive him and dismiss the case.
    """

    print("Content Preview:")
    print("-" * 100)
    print(blog_content[:200] + "...")
    print("-" * 100 + "\n")
    
    print("Starting verification process...\n")

    # Run verification
    report = await service.verify_legal_blog(blog_content, blog_id=blog_id)

    # Build JSON result
    json_result = {
        "blog_id": report.blog_id,
        "timestamp": report.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "claims": {
            "total_extracted": report.total_claims_extracted,
            "verifiable": report.verifiable_claims,
            "verified": report.verified_claims,
        },
        "metrics": {
            "accuracy_score": report.accuracy_score,
            "confidence_score": report.confidence_score,
        },
        "claims_breakdown": report.claims_breakdown,
        "fact_checks": [
            {
                "claim": fc.claim,
                "verdict": fc.verdict,
                "source": fc.source,
                "source_type": fc.source_type,
                "authority": fc.legal_authority_level,
                "citation": fc.citation_provided,
            }
            for fc in report.fact_checks[:10]
        ],
        "recommendations": report.recommendations,
    }

    # Save to JSON file
    output_path = f"enhanced_fact_check_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(json_result, f, indent=4)

    print(f"\nJSON report saved as: {output_path}")


if __name__ == "__main__":
    asyncio.run(run_enhanced_test())