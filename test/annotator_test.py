import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
#
from app.services.auto_annotate.document_annotator import DocumentAnnotator

def test_annotation():
    """Test document annotation with single query"""
    
    # Initialize
    annotator = DocumentAnnotator()
    
    # Test parameters
    pdf_path = input("Enter the path to the PDF document: ").strip()
    query = "Extract all important dates mentioned in the document."
    
    print("=" * 70)
    print("TESTING DOCUMENT ANNOTATOR")
    print("=" * 70)
    print(f"\nPDF: {pdf_path}")
    print(f"Query: {query}\n")
    
    # Run annotation
    result = annotator.annotate(pdf_path, query)
    
    # Display results
    print(f"Found {result['total']} annotations in {result['time']}s\n")
    
    print("=" * 70)
    print("JSON OUTPUT")
    print("=" * 70)
    # print(json.dumps(result, indent=2, ensure_ascii=False))
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\n✓ Full output saved to: result.json")

if __name__ == "__main__":
    test_annotation()
