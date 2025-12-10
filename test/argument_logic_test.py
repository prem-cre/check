import asyncio
from app.services.argument_logic_checker.argument_logic import analyze_document, analyze_document_async, health_check
from app.config.settings import settings
import json
import time

def print_separator(title):
    print("\n" + "=" * 80)
    print(f" {title}")
    print("=" * 80 + "\n")

def test_api_key():
    print_separator("Configuration Check")
    
    if not settings.GROQ_API_KEY:
        print("❌ GROQ_API_KEY is NOT set in .env file!")
        print("\nPlease add to .env:")
        print("  GROQ_API_KEY=your_key_here")
        print("\nGet your free API key at: https://console.groq.com/")
        return False
    else:
        print("✓ GROQ_API_KEY is set")
        print(f"  Model: {settings.groq_model_name}")
        print(f"  Temperature: {settings.groq_temperature}")
        print(f"  Max Tokens: {settings.groq_max_tokens}")
        return True

def test_health():
    print_separator("Health Check")
    
    status = health_check()
    print(json.dumps(status, indent=2))
    
    if not status.get('ready'):
        print("\n❌ Service is not ready!")
        return False
    
    print("\n✓ Service is ready")
    return True

def test_two_lines_sync():
    print_separator("Test 1: Two Contradicting Lines (Sync)")
    
    paragraph = """The Indian government has taken a landmark step by enacting the Digital Personal Data Protection Act, 2023. The Digital Personal Data Protection Act was never passed."""
    
    print(f"Input paragraph:\n{paragraph}\n")
    
    start_time = time.time()
    result = analyze_document(paragraph)
    elapsed = (time.time() - start_time) * 1000
    
    print(f"Lines detected: {result['lines_detected']}")
    print(f"Contradiction sets found: {len(result['contradiction_sets'])}")
    print(f"Processing time: {elapsed:.0f}ms\n")
    
    if result.get('error'):
        print(f"ERROR: {result['error']}")
        return False
    
    for cset in result['contradiction_sets']:
        print(f"{cset['set_id'].upper()} - Overall Score: {cset['score']:.1f}%")
        print("-" * 80)
        
        for contradiction in cset['contradictions']:
            print(f"\nContradiction Score: {contradiction['contradiction_score']:.1f}%")
            print(f"Confidence: {contradiction['confidence']:.1f}%\n")
            
            print(f"Line 1 ({contradiction['line1']['id']}):")
            print(f"  \"{contradiction['line1']['text']}\"")
            print(f"  Suggestion: \"{contradiction['suggestions'][contradiction['line1']['id']]}\"\n")
            
            print(f"Line 2 ({contradiction['line2']['id']}):")
            print(f"  \"{contradiction['line2']['text']}\"")
            print(f"  Suggestion: \"{contradiction['suggestions'][contradiction['line2']['id']]}\"\n")
    
    return True

async def test_two_lines_async():
    print_separator("Test 2: Two Contradicting Lines (Async)")
    
    paragraph = """The Indian government has taken a landmark step by enacting the Digital Personal Data Protection Act, 2023. The Digital Personal Data Protection Act was never passed."""
    
    print(f"Input paragraph:\n{paragraph}\n")
    
    start_time = time.time()
    result = await analyze_document_async(paragraph)
    elapsed = (time.time() - start_time) * 1000
    
    print(f"Lines detected: {result['lines_detected']}")
    print(f"Contradiction sets found: {len(result['contradiction_sets'])}")
    print(f"Processing time: {elapsed:.0f}ms\n")
    
    if result.get('error'):
        print(f"ERROR: {result['error']}")
        return False
    
    for cset in result['contradiction_sets']:
        print(f"{cset['set_id'].upper()} - Score: {cset['score']:.1f}%")
    
    return True

async def test_six_lines_async():
    print_separator("Test 3: Six Contradicting Lines (Async)")
    
    paragraph = """The Indian government has taken a landmark step by enacting the Digital Personal Data Protection Act, 2023. India has no comprehensive data protection law. The DPDPA protects personal data in the digital realm. There are no rights for individuals regarding their personal data. Data Fiduciaries have clear responsibilities under the Act. Organizations collecting data have no legal obligations."""
    
    print(f"Input paragraph:\n{paragraph}\n")
    
    start_time = time.time()
    result = await analyze_document_async(paragraph)
    elapsed = (time.time() - start_time) * 1000
    
    print(f"Lines detected: {result['lines_detected']}")
    print(f"Contradiction sets found: {len(result['contradiction_sets'])}")
    print(f"Processing time: {elapsed:.0f}ms\n")
    
    if result.get('error'):
        print(f"ERROR: {result['error']}")
        return False
    
    for cset in result['contradiction_sets']:
        print(f"\n{cset['set_id'].upper()} - Overall Score: {cset['score']:.1f}%")
        print("-" * 80)
        print(f"Lines involved: {', '.join([l['id'] for l in cset['lines']])}\n")
        
        for idx, contradiction in enumerate(cset['contradictions'], 1):
            print(f"Contradiction #{idx}:")
            print(f"  Score: {contradiction['contradiction_score']:.1f}%")
            print(f"  Between: {contradiction['line1']['id']} ↔ {contradiction['line2']['id']}")
    
    return True

async def test_no_contradictions_async():
    print_separator("Test 4: No Contradictions (Async)")
    
    paragraph = """The Digital Personal Data Protection Act was enacted in 2023. This law aims to protect personal data. It establishes clear guidelines for data processing."""
    
    print(f"Input paragraph:\n{paragraph}\n")
    
    start_time = time.time()
    result = await analyze_document_async(paragraph)
    elapsed = (time.time() - start_time) * 1000
    
    print(f"Lines detected: {result['lines_detected']}")
    print(f"Contradiction sets found: {len(result['contradiction_sets'])}")
    print(f"Processing time: {elapsed:.0f}ms\n")
    
    if len(result['contradiction_sets']) == 0:
        print("✓ No contradictions found (as expected)")
        return True
    else:
        print("⚠ Unexpected contradictions found")
        return False

async def test_batch_processing_async():
    print_separator("Test 5: Batch Processing (Async)")
    
    paragraphs = [
        "The law was passed in 2023. The law was never enacted.",
        "Revenue grew by 50%. The company faced financial challenges.",
        "All data is protected. There are no privacy safeguards.",
        "The policy is mandatory. Compliance is optional."
    ]
    
    print(f"Processing {len(paragraphs)} paragraphs concurrently...\n")
    
    start_time = time.time()
    tasks = [analyze_document_async(para) for para in paragraphs]
    results = await asyncio.gather(*tasks)
    elapsed = (time.time() - start_time) * 1000
    
    print(f"Total processing time: {elapsed:.0f}ms")
    print(f"Average per paragraph: {elapsed/len(paragraphs):.0f}ms\n")
    
    for i, result in enumerate(results, 1):
        status = "✓" if len(result['contradiction_sets']) > 0 else "○"
        print(f"{status} Paragraph {i}: {len(result['contradiction_sets'])} contradiction(s)")
    
    return True

async def test_mild_contradiction_async():
    print_separator("Test 6: Mild Contradiction (Async)")
    
    paragraph = """The company revenue grew by 50% last year. However, the company faced some financial challenges."""
    
    print(f"Input paragraph:\n{paragraph}\n")
    
    start_time = time.time()
    result = await analyze_document_async(paragraph)
    elapsed = (time.time() - start_time) * 1000
    
    print(f"Lines detected: {result['lines_detected']}")
    print(f"Contradiction sets found: {len(result['contradiction_sets'])}")
    print(f"Processing time: {elapsed:.0f}ms\n")
    
    if result.get('error'):
        print(f"ERROR: {result['error']}")
        return False
    
    for cset in result['contradiction_sets']:
        print(f"{cset['set_id'].upper()} - Score: {cset['score']:.1f}%")
        for contradiction in cset['contradictions']:
            print(f"\nType: {'Mild' if contradiction['contradiction_score'] < 70 else 'Moderate'} Contradiction")
            print(f"Score: {contradiction['contradiction_score']:.1f}%")
    
    return True

async def run_async_tests():
    print("\n" + "=" * 80)
    print(" ARGUMENT LOGIC CHECKER - COMPREHENSIVE TEST SUITE")
    print("=" * 80)
    
    if not test_api_key():
        return
    
    if not test_health():
        return
    
    try:
        test_two_lines_sync()
        
        await test_two_lines_async()
        await test_six_lines_async()
        await test_no_contradictions_async()
        await test_mild_contradiction_async()
        await test_batch_processing_async()
        
        print_separator("All Tests Completed")
        print("✓ All tests finished successfully!")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

def main():
    asyncio.run(run_async_tests())

if __name__ == '__main__':
    main()
