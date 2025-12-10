

import json
import sys
import os
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.services.explore_service.explore_engine import CompleteExploreEngine


class ExploreEngineEdgeCaseTester:
    def __init__(self):
        self.engine = CompleteExploreEngine()
        self.test_results = []
    
    def print_separator(self, title):
        print("\n" + "=" * 100)
        print(f"  {title}")
        print("=" * 100 + "\n")
    
    def run_test(self, test_name, query, user_content, expected_stance=None):
        self.print_separator(f"TEST: {test_name}")
        print(f"Query: {query}")
        print(f"User Content Length: {len(user_content)} characters")
        print(f"Expected Stance: {expected_stance or 'N/A'}\n")
        
        try:
            start_time = datetime.now()
            result = self.engine.search_legal_documents(
                query=query,
                user_content=user_content,
                top_k=15
            )
            end_time = datetime.now()
            processing_time = (end_time - start_time).total_seconds()
            
            # Analyze results
            analysis = {
                "test_name": test_name,
                "success": result.get("success", False),
                "total_results": result.get("total_results", 0),
                "processing_time_seconds": round(processing_time, 2),
                "content_analysis": result.get("content_analysis", {}),
                "sources": self._analyze_sources(result.get("results", [])),
                "has_detailed_summaries": self._check_detailed_summaries(result.get("results", [])),
                "stance_detected": result.get("content_analysis", {}).get("user_stance", "UNKNOWN"),
                "stance_correct": result.get("content_analysis", {}).get("user_stance") == expected_stance if expected_stance else None
            }
            
            self.test_results.append(analysis)
            
            # Print summary
            print(f"✅ Success: {result['success']}")
            print(f"📊 Total Results: {result['total_results']}")
            print(f"⏱️  Processing Time: {processing_time:.2f} seconds")
            print(f"\n🎯 Content Analysis:")
            print(f"  - Topic: {result['content_analysis'].get('topic', 'N/A')}")
            print(f"  - Case Type: {result['content_analysis'].get('case_type', 'N/A')}")
            print(f"  - User Stance: {result['content_analysis'].get('user_stance', 'N/A')}")
            print(f"  - Key Arguments: {len(result['content_analysis'].get('key_arguments', []))}")
            print(f"  - Legal Issues: {len(result['content_analysis'].get('legal_issues', []))}")
            
            print(f"\n📚 Sources Breakdown:")
            for source, count in analysis['sources'].items():
                print(f"  - {source}: {count}")
            
            print(f"\n📝 Sample Results (First 3):")
            for i, res in enumerate(result.get("results", [])[:3], 1):
                print(f"\n  {i}. {res['title']}")
                print(f"     Source: {res['source']}")
                print(f"     Has Detailed Summary: {'✅' if res.get('detailed_summary') else '❌'}")
            
            print(f"\n💾 Full JSON Response:")
            print(json.dumps(result, indent=2, ensure_ascii=False))
            
            return analysis
            
        except Exception as e:
            error_result = {
                "test_name": test_name,
                "success": False,
                "error": str(e)
            }
            self.test_results.append(error_result)
            print(f"❌ Test Failed: {e}")
            return error_result
    
    def _analyze_sources(self, results):
        sources = {}
        for result in results:
            source = result.get("source", "Unknown")
            sources[source] = sources.get(source, 0) + 1
        return sources
    
    def _check_detailed_summaries(self, results):
        total = len(results)
        with_summaries = sum(1 for r in results if r.get("detailed_summary"))
        return f"{with_summaries}/{total}"
    
    def print_final_summary(self):
        self.print_separator("FINAL TEST SUMMARY")
        
        total_tests = len(self.test_results)
        successful_tests = sum(1 for t in self.test_results if t.get("success", False))
        
        print(f"Total Tests: {total_tests}")
        print(f"Successful: {successful_tests}")
        print(f"Failed: {total_tests - successful_tests}")
        print(f"Success Rate: {(successful_tests/total_tests*100):.1f}%\n")
        
        print("📊 Test Results Summary:\n")
        for i, test in enumerate(self.test_results, 1):
            status = "✅ PASS" if test.get("success", False) else "❌ FAIL"
            print(f"{i}. {status} - {test['test_name']}")
            if test.get("success"):
                print(f"   Results: {test.get('total_results', 0)}, "
                      f"Time: {test.get('processing_time_seconds', 0)}s, "
                      f"Stance: {test.get('stance_detected', 'N/A')}")
        
        print("\n" + "=" * 100)


def run_all_tests():
    tester = ExploreEngineEdgeCaseTester()
    
    # Test 1: Supporting Stance with Clear Arguments
    tester.run_test(
        test_name="Supporting Stance - DPDPA",
        query="Digital Personal Data Protection Act 2023",
        user_content="""
        The Digital Personal Data Protection Act, 2023 (DPDPA) is a landmark legislation that India desperately needed. 
        In an era where data breaches are becoming increasingly common and personal information is being misused by 
        corporations, this Act provides a much-needed legal framework to protect citizens.
        
        I strongly support this Act because it establishes clear guidelines for data processing, gives individuals 
        control over their personal data, and imposes penalties on organizations that violate privacy rights. 
        The Act's emphasis on consent, transparency, and accountability is exactly what our digital economy needs.
        
        Furthermore, the Act's provisions regarding the right to be forgotten and data portability align India with 
        global best practices. This is a positive step towards building a trustworthy digital ecosystem.
        """,
        expected_stance="SUPPORTING"
    )
    
    # Test 2: Contradicting Stance with Strong Opposition
    tester.run_test(
        test_name="Contradicting Stance - Section 498A",
        query="Section 498A IPC",
        user_content="""
        Section 498A of the Indian Penal Code has become one of the most misused laws in India. While it was 
        enacted with the noble intention of protecting women from dowry harassment, it has turned into a weapon 
        for false accusations and extortion.
        
        I strongly oppose the current implementation of this law. The Supreme Court itself has observed that this 
        provision is being grossly misused. Innocent men and their families are being arrested without proper 
        investigation, leading to harassment and social stigma.
        
        The law needs urgent reform. The automatic arrest provision should be removed, and there should be 
        mandatory preliminary inquiry before filing charges. False accusers should also face penalties.
        """,
        expected_stance="CONTRADICTING"
    )
    
    # Test 3: Mixed/Neutral Stance
    tester.run_test(
        test_name="Mixed Stance - Aadhaar Privacy",
        query="Aadhaar Privacy Constitutional Validity",
        user_content="""
        The Aadhaar system presents a complex constitutional challenge. On one hand, it has revolutionized 
        welfare delivery and reduced leakages in government subsidies. The Puttaswamy judgment's validation 
        of Aadhaar with certain conditions was a balanced approach.
        
        However, concerns about privacy and data security remain valid. The centralized database poses risks 
        of surveillance and potential misuse. While Aadhaar has benefits for financial inclusion, the mandatory 
        linking requirements raise questions about proportionality.
        
        A nuanced approach is needed that preserves Aadhaar's benefits while strengthening privacy safeguards 
        and limiting its mandatory use only where strictly necessary.
        """,
        expected_stance="MIXED"
    )
    
    # Test 4: Empty User Content (Edge Case)
    tester.run_test(
        test_name="Empty User Content",
        query="Right to Privacy Fundamental Right",
        user_content="",
        expected_stance="NEUTRAL"
    )
    
    # Test 5: Very Short User Content
    tester.run_test(
        test_name="Very Short Content",
        query="Article 21 Constitution",
        user_content="Article 21 is important for protecting life and liberty.",
        expected_stance="NEUTRAL"
    )
    
    # Test 6: Criminal Law Context
    tester.run_test(
        test_name="Criminal Law - Murder Case",
        query="Section 302 IPC murder conviction",
        user_content="""
        The conviction under Section 302 IPC requires establishing intent and premeditation beyond reasonable doubt. 
        In this case, the prosecution has failed to prove motive and opportunity. The circumstantial evidence is 
        weak and contradictory witness statements raise serious doubts.
        
        The accused should be given the benefit of doubt as per established criminal jurisprudence. The case law 
        from Sharad Birdhichand Sarda v. State of Maharashtra clearly establishes that circumstantial evidence 
        must form a complete chain pointing only to the accused's guilt.
        """,
        expected_stance="CONTRADICTING"
    )
    
    # Test 7: Constitutional Law with Technical Terms
    tester.run_test(
        test_name="Constitutional Law - Judicial Review",
        query="Kesavananda Bharati basic structure doctrine",
        user_content="""
        The basic structure doctrine established in Kesavananda Bharati v. State of Kerala is the cornerstone 
        of Indian constitutional law. This doctrine prevents amendments that would alter the fundamental framework 
        of the Constitution.
        
        This judicial creativity was necessary to prevent majoritarian abuse of the amendment power under Article 368. 
        The Supreme Court's intervention safeguards democracy, federalism, and judicial independence from executive 
        overreach. This is a positive development in constitutional interpretation.
        """,
        expected_stance="SUPPORTING"
    )
    
    # Test 8: Very Long Content (Stress Test)
    tester.run_test(
        test_name="Very Long Content - Stress Test",
        query="Contract Act 1872",
        user_content="""
        The Indian Contract Act, 1872 is one of the oldest and most fundamental pieces of commercial legislation 
        in India. It governs the formation, performance, and enforcement of contracts between parties.
        """ + " This is important because commercial transactions depend on legal certainty." * 100,  # Very long
        expected_stance="NEUTRAL"
    )
    
    # Test 9: Ambiguous Query
    tester.run_test(
        test_name="Ambiguous Query",
        query="justice",
        user_content="""
        Justice is a fundamental concept in legal systems worldwide. It ensures fairness, equality, and 
        protection of rights for all citizens.
        """,
        expected_stance="NEUTRAL"
    )
    
    # Test 10: Special Characters in Query
    tester.run_test(
        test_name="Special Characters Query",
        query="Section 377 IPC - LGBTQ+ Rights (Navtej Singh Johar)",
        user_content="""
        The landmark Navtej Singh Johar judgment decriminalizing Section 377 was a historic victory for LGBTQ+ rights. 
        The Supreme Court's recognition that consensual same-sex relationships are protected under Article 21 is 
        a progressive interpretation of constitutional rights.
        
        I fully support this judgment as it upholds human dignity, equality, and personal liberty.
        """,
        expected_stance="SUPPORTING"
    )
    
    # Print final summary
    tester.print_final_summary()


if __name__ == "__main__":
    print("\n" + "=" * 100)
    print("  EXPLORE ENGINE - COMPREHENSIVE EDGE CASE TESTING")
    print("=" * 100)
    
    run_all_tests()
