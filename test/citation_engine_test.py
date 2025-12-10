import sys
import json
from enum import Enum
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.citation_engine.engine import CompleteEnhancedCitationEngine
from app.services.citation_engine.models import CitationFormat

class EnumEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, Enum):
            return obj.value
        try:
            return super().default(obj)
        except TypeError:
            return str(obj)



blog_ipr = """
The right to privacy in India is a fundamental right that has been recognized by the Supreme Court of India through landmark judgments, most notably in the Puttaswamy case (2017) which established that privacy is an inherent part of Article 21 of the Indian Constitution. The Supreme Court held that privacy encompasses personal autonomy, bodily autonomy, and informational privacy. However, this right is not absolute and can be restricted by the State on grounds of public interest, national security, and public morality as per the constitutional framework. Justice Chandrachud's concurring opinion emphasized the need for a privacy framework that balances individual rights with state interests, particularly in the context of surveillance and data collection by both governmental and private entities. The judgment has since become the foundational law for all privacy-related matters in India.
In the employment context, the Information Technology Act 2000 and the proposed Digital Personal Data Protection Act 2023 form the legal framework for protecting employee data and establishing guidelines for data processors. Section 43A of the IT Act imposes civil liability on entities for unauthorized access to sensitive personal data, while Section 66 provides criminal penalties for unauthorized access. The Right to Information Act 2005 also intersects with workplace privacy, particularly when employees seek transparency about their data usage. Additionally, the National Commission for Women has issued guidelines on workplace surveillance, noting that while employers have a legitimate interest in monitoring work activities, excessive surveillance violates employee privacy rights and dignity. Recent high court judgments, particularly from the Delhi High Court and Bombay High Court, have established that even in employment relationships, unrestricted workplace surveillance without employee consent is violable of Article 21 rights, balancing organizational security with individual privacy expectations.
"""
print("=" * 80)
print("TEST: New Blog - Intellectual Property Rights (Fresh Topic)")
print("=" * 80)

engine = CompleteEnhancedCitationEngine()

result = engine.get_enhanced_citations(
    blog_content=blog_ipr,
    format_style=CitationFormat.INDIAN_LEGAL,
    validate_citations=True,
    previous_word_count=0
)
 
print(json.dumps(result, indent=2, cls=EnumEncoder))