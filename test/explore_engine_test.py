import sys
from pathlib import Path
# ensure project root is on sys.path so `import app.*` works when running this file directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
from app.services.explore_service.explore_engine import CompleteExploreEngine


def test_explore_engine():
    engine = CompleteExploreEngine()
    
    query = "Aadhaar privacy right to privacy Article 21 Constitution"
    user_content = """The Supreme Court's landmark judgment in Justice K.S. Puttaswamy (Retd.) v. Union of India (2017) declared privacy as a fundamental right under Article 21 of the Constitution. However, the subsequent validation of the Aadhaar Act in 2018 has created a legal paradox. While the Court acknowledged the right to privacy, it simultaneously upheld a massive biometric database that collects fingerprints, iris scans, and demographic information of over 1.3 billion Indians.

The Aadhaar system, initially conceived as a voluntary identification program, has become virtually mandatory for accessing government subsidies, bank accounts, mobile connections, and even school admissions. Critics argue this violates the proportionality test established in the Puttaswamy judgment. The Court mandated that any invasion of privacy must be justified by a legitimate state interest, proportionate to the objective, and accompanied by procedural safeguards.

Despite the Supreme Court striking down Section 57 of the Aadhaar Act (which allowed private entities to use Aadhaar authentication), reports of data breaches have been alarming. In 2019, a security researcher discovered a database leak exposing Aadhaar details of millions of Indians. The Unique Identification Authority of India (UIDAI) has been criticized for inadequate security measures and lack of transparency.

The debate extends beyond security concerns. The linking of Aadhaar with various services creates a surveillance infrastructure that tracks citizen movements, transactions, and social interactions. Civil liberty organizations argue this enables a "digital panopticon" where the state can monitor every aspect of a person's life. The lack of a robust data protection law until the Digital Personal Data Protection Act, 2023 further exacerbates these concerns.

However, proponents argue that Aadhaar has successfully curbed welfare fraud, eliminated ghost beneficiaries, and saved billions in government subsidies. The Direct Benefit Transfer (DBT) scheme has ensured subsidies reach intended recipients directly. Yet, the exclusion errors—where genuine beneficiaries are denied services due to authentication failures—raise serious questions about the system's reliability.

The legal framework surrounding Aadhaar remains in flux. While the 2018 judgment imposed certain restrictions, subsequent government notifications have tried to expand Aadhaar's scope. The tension between technological convenience, financial inclusion, and constitutional rights represents one of the most significant legal challenges of our digital age.
"""
    
    
    
    result = engine.search_legal_documents(
        query=query,
        user_content=user_content,
        top_k=30
    )
    
    with open("test_output.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    test_explore_engine()