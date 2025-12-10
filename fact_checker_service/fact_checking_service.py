import os
import glob
import pickle
import re
import json
import time
from typing import List, Dict, Any, TypedDict



from groq import BadRequestError
from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field


from app.config.settings import settings
import os
import logging


logger = logging.getLogger(__name__)




if not settings.GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY must be set in environment variables or .env file")


os.environ["GEMINI_API_KEY"] = settings.GEMINI_API_KEY


try:
    llm = ChatGoogleGenerativeAI(
    model=settings.GEMINI_MODEL_NAME,
    temperature=0.3,
    
    google_api_key=os.getenv("GEMINI_API_KEY"),
    streaming=False,
    verbose=settings.debug,
)
except Exception as e:
    logger.error(f"Failed to initialize Google api: {str(e)}")
    raise


# @title Define Pydantic Models for Structured Output
from pydantic import BaseModel, Field
from typing import List


class CheckResult(BaseModel):
    """Represents the result of a single check (primary or secondary)."""
    violation_score: float = Field(..., description="A score from 0.0 (compliant) to 1.0 (severe violations).")
    has_violations: bool = Field(..., description="True if the score indicates a violation, otherwise false.")
    violation_types: List[str] = Field(..., description="A list of specific violation types found.")
    summary: str = Field(..., description="A brief summary of the findings.")


class ParallelChecksResult(BaseModel):
    """The combined output of the parallel analysis in a single structure."""
    primary_check: CheckResult = Field(..., description="Results from the critical legal accuracy check.")
    secondary_check: CheckResult = Field(..., description="Results from the compliance and professional standards check.")




class ViolationDetail(BaseModel):
    """Detailed information about a single violation found in a sentence."""
    sentence: str = Field(..., description="The exact sentence where the violation occurred.")
    violation_type: str = Field(..., description="The specific type of violation detected.")
    severity: str = Field(..., description="The severity of the violation (critical, high, medium, low).")
    explanation: str = Field(..., description="A concise explanation of why the sentence is a violation.")
    # FIX: Added the new field as requested
    corrected_sentence: str = Field(..., description="A corrected, compliant version of the sentence.")


class ViolationAnalysisResult(BaseModel):
    """The complete list of all detailed violations found in the text."""
    violations: List[ViolationDetail] = Field(..., description="A list of all violation details. Should be empty if no violations are found.")


from typing import TypedDict, List, Dict, Any


class ComplianceState(TypedDict):
    input_text: str
    context: str  
    primary_check: Dict[str, Any]
    secondary_check: Dict[str, Any]
    merged_check: Dict[str, Any]
    violations: List[Dict[str, Any]]
    final_output: Dict[str, Any]


from app.services.vectordb_service.vector_database import VectorDB


def retrieve_context(state: ComplianceState) -> dict:
    """Retrieves relevant context from VectorDB for compliance rules."""
    logger.info("Retrieving context from VectorDB...")


    try:
        # Define compliance rules for legal writing accuracy
        rules = [
            {
                "rule_id": "COMP001",
                "category": "legal_accuracy",
                "rule": "Law citations and rules for writing about Indian legal topics must be accurate and verifiable.",
                "description": "Ensures proper citation format for Indian legal cases and rules for writing format",
                "severity": "high",
            },
            {
                "rule_id": "COMP002",
                "category": "citation_format",
                "rule": "Legal citations must follow proper Indian legal citation format.",
                "description": "Citations should include proper court names, year, and case numbers where applicable",
                "severity": "high",
            },
            {
                "rule_id": "COMP003",
                "category": "factual_accuracy",
                "rule": "All statements about Indian laws must be factually accurate and current.",
                "description": "Content must reflect current law and not spread misinformation about legal processes",
                "severity": "critical",
            }
        ]


        # Add compliance rules to VectorDB
        for rule in rules:
            try:
                VectorDB.add_compliance_rule(rule)
            except Exception as e:
                logger.error(f"Failed to add compliance rule {rule['rule_id']}: {str(e)}")


        # Search for relevant rules
        matching_rules = VectorDB.search_compliance_rules(
            content=state["input_text"],
            top_k=5
        )


        if matching_rules:
            context = "\n\n---\n\n".join([
                f"Rule: {r['rule']}\nCategory: {r['category']}\nDescription: {r['description']}\nSeverity: {r['severity']}"
                for r in matching_rules
            ])
            logger.info(f"Retrieved {len(matching_rules)} compliance rules as context.")
        else:
            context = "No relevant compliance rules found."
            logger.warning("No matching compliance rules found for the input text.")


    except Exception as e:
        logger.error(f"Error retrieving context from VectorDB: {str(e)}")
        context = "Error retrieving compliance rules. Using baseline legal accuracy checks."
    return {"context": context}


from langchain_core.prompts import ChatPromptTemplate
from langchain_core.exceptions import OutputParserException


def fast_parallel_initial_check(state: ComplianceState) -> dict:
    structured_llm = llm.with_structured_output(ParallelChecksResult)
    prompt = ChatPromptTemplate.from_template("""
You are a dual-persona legal analysis AI. You must analyze the text from two perspectives simultaneously: a Critical Legal Expert and a Compliance Auditor.


**Relevant Legal Context from Documents:**
{context}


**Text to Analyze:**
{text}


**Instructions:**
Analyze the text and provide a single JSON response containing two nested objects: `primary_check` and `secondary_check`.


**1. Primary Check (Critical Legal Expert Persona):**
   - **Focus:** CRITICAL legal violations, factual falsehoods, dangerous misinformation.
   - **Scoring:** 0.0 (accurate) to 1.0 (severely incorrect).
   - **Ignore:** Minor tone/grammar issues.


**2. Secondary Check (Compliance Auditor Persona):**
   - **Focus:** Policy violations (grPC, LawVriksh), unprofessional language, missing citations, ambiguity.
   - **Scoring:** 0.0 (compliant) to 1.0 (major compliance failures).
   - **Ignore:** Minor typos.


Provide your complete analysis in the required JSON format. Ensure all strings are valid.
""")


    chain = prompt | structured_llm


    try:
        result: ParallelChecksResult = chain.invoke({
            "text": state["input_text"],
            "context": state["context"]
        })
    except (OutputParserException, Exception) as e:
        print(f"   - ⚠ Error in parallel check. Using fallback. Error: {e}")
        result = ParallelChecksResult(
            primary_check=CheckResult(violation_score=0, has_violations=False, violation_types=[], summary="Error parsing initial check."),
            secondary_check=CheckResult(violation_score=0, has_violations=False, violation_types=[], summary="Error parsing initial check.")
        )


    primary_result = result.primary_check.model_dump()
    secondary_result = result.secondary_check.model_dump()


    primary_score = primary_result.get("violation_score", 0)
    secondary_score = secondary_result.get("violation_score", 0)
    merged_score = (primary_score * 0.65) + (secondary_score * 0.35)


    primary_types = set(primary_result.get("violation_types", []))
    secondary_types = set(secondary_result.get("violation_types", []))
    all_violation_types = list(primary_types.union(secondary_types))


    has_violations = (
        merged_score >= 0.3 or
        primary_score >= 0.5 or
        secondary_score >= 0.6
    )


    combined_summary = f"""Critical Analysis: {primary_result.get('summary', 'N/A')}
Compliance Analysis: {secondary_result.get('summary', 'N/A')}"""


    merged_result = {
        "violation_score": round(merged_score, 2),
        "has_violations": has_violations,
        "violation_types": all_violation_types,
        "summary": combined_summary.strip(),
        "primary_score": round(primary_score, 2),
        "secondary_score": round(secondary_score, 2),
        "detection_confidence": "high" if abs(primary_score - secondary_score) < 0.25 else "medium"
    }


    return {
        "primary_check": primary_result,
        "secondary_check": secondary_result,
        "merged_check": merged_result
    }


def should_continue(state: ComplianceState) -> str:


    merged_check = state["merged_check"]
    has_violations = merged_check.get("has_violations", False)
    score = merged_check.get("violation_score", 0)
    if has_violations:
        return "analyze_violations"
    else:
        return "no_violations_output"


# from groq.types.chat import ChatCompletion
from groq import BadRequestError


def holistic_sentence_analysis(state: ComplianceState) -> dict:
    structured_llm = llm.with_structured_output(ViolationAnalysisResult)
    merged_check = state["merged_check"]
    prompt = ChatPromptTemplate.from_template("""
You are a legal compliance analyst and editor. An initial screening of the text below has detected potential violations. Your task is to perform a detailed analysis, identify every specific violation, and provide a corrected version of the offending sentence.
**Initial Findings Summary:**
{summary}
                                             
**Potential Violation Types Detected:**
{violation_types}


**Relevant Legal Context from Documents:**
{context}


**Full Text to Analyze:**
{text}


**Instructions:**
1. Read the entire text.
2. For EACH sentence that contains a violation, create a JSON object with the following fields:
   - `sentence`: The exact original sentence with the violation.
   - `violation_type`: The specific type of violation.
   - `severity`: The severity (critical, high, medium, low).
   - `explanation`: A concise explanation of what is wrong.
   - `corrected_sentence`: **A rewritten, compliant, and factually accurate version of the sentence.**
3. Combine all these objects into a final list under the "violations" key.
4. If, upon closer inspection, you find no specific sentences with violations, return an empty "violations" list.
5. **CRITICAL JSON RULE:** Your output MUST be a single, valid JSON object. All strings inside the JSON must be correctly formatted. Properly escape any special characters like apostrophes (') or double quotes (").
""")


    chain = prompt | structured_llm
    violations = []


    try:
        result: ViolationAnalysisResult = chain.invoke({
            "text": state["input_text"],
            "context": state["context"],
            "summary": merged_check["summary"],
            "violation_types": ", ".join(merged_check["violation_types"])
        })
        violations = [v.model_dump() for v in result.violations]
    except BadRequestError as e:
        print(f"   - Groq Error: {e}")
        violations = []
    return {"violations": violations}


def no_violations_output(state: ComplianceState) -> dict:
    """Generate output when no violations are detected."""
    merged_check = state["merged_check"]
    output = {
       
       
        "score": merged_check.get("violation_score", 0),
        "primary_score": merged_check.get("primary_score", 0),
        "secondary_score": merged_check.get("secondary_score", 0),
        "summary": "Text passes all compliance checks."
    }
 
    return {"final_output": output}




def generate_summary(state: ComplianceState) -> dict:
    """Generate comprehensive summary of all violations found."""
    violations = state.get("violations")
    if not violations:
        return no_violations_output(state)


    merged_check = state["merged_check"]


    output = {
        "status": "violations_detected",
        "overall_score": merged_check.get("violation_score", 0),
        "detection_confidence": merged_check.get("detection_confidence", "unknown"),
        "total_violations": len(violations),
        "violations": violations,


     }
    return {"final_output": output}




from langgraph.graph import StateGraph, END


workflow = StateGraph(ComplianceState)
workflow.add_node("retrieve_context", retrieve_context)
workflow.add_node("parallel_check", fast_parallel_initial_check)
workflow.add_node("analyze_violations", holistic_sentence_analysis)
workflow.add_node("no_violations", no_violations_output)
workflow.add_node("generate_summary", generate_summary)


workflow.set_entry_point("retrieve_context")
workflow.add_edge("retrieve_context", "parallel_check")                                                                                          


workflow.add_conditional_edges(
    "parallel_check",
    should_continue,
    {
        "analyze_violations": "analyze_violations",
        "no_violations_output": "no_violations"
    }
)
workflow.add_edge("analyze_violations", "generate_summary")
workflow.add_edge("no_violations", END)
workflow.add_edge("generate_summary", END)
fast_compliance_checker = workflow.compile()





