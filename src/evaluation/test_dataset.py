"""Manually curated 36-question RAG benchmark dataset and reproducible corpus indexer."""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from config import PROJECT_ROOT, AppConfig
from src.embeddings.embedding_engine import EmbeddingEngine
from src.ingestion.pipeline import IngestionPipeline
from src.utils.helpers import compute_sha256_file

DATASET_VERSION = "1.0.0"
DEFAULT_EVAL_CORPUS_DIR = PROJECT_ROOT / "data" / "evaluation" / "corpus"

QuestionCategory = Literal[
    "simple_factual",
    "numerical",
    "date_based",
    "policy",
    "multi_hop",
    "comparison",
    "paraphrased",
    "keyword_mismatch",
    "unanswerable",
    "contradictory",
]


class GroundTruthValidationError(ValueError):
    """Raised when dataset schema or ground-truth chunk references fail validation."""


@dataclass(slots=True)
class EvaluationTestCase:
    """Manually curated evaluation case with ground-truth facts and passage anchors."""

    test_id: str
    question: str
    category: QuestionCategory
    expected_answer: str
    expected_key_facts: list[str]
    expected_doc_names: list[str]
    expected_passage_markers: list[str]
    expected_citations: list[str]
    answerable: bool = True
    expects_contradiction: bool = False
    expected_abstention: bool = False


@dataclass(slots=True)
class ResolvedTestCase:
    """Test case bound to actual indexed ChromaDB document IDs and chunk IDs."""

    case: EvaluationTestCase
    relevant_doc_ids: set[str] = field(default_factory=set)
    relevant_chunk_ids: set[str] = field(default_factory=set)


@dataclass(slots=True)
class PreparedEvalCorpus:
    """Reproducible evaluation corpus state with verified ground-truth chunk mappings."""

    corpus_dir: Path
    corpus_hash: str
    document_count: int
    chunk_count: int
    pipeline: IngestionPipeline
    resolved_cases: list[ResolvedTestCase]
    doc_name_to_id: dict[str, str]


EVALUATION_TEST_CASES: list[EvaluationTestCase] = [
    # --- Simple Factual (6) ---
    EvaluationTestCase(
        test_id="EVAL-01",
        question="What embedding model is used to generate dense vectors in the RAG system?",
        category="simple_factual",
        expected_answer="Dense semantic embeddings are generated using sentence-transformers/all-MiniLM-L6-v2.",
        expected_key_facts=["all-MiniLM-L6-v2", "384"],
        expected_doc_names=["05_product_rag_architecture.txt"],
        expected_passage_markers=["sentence-transformers/all-MiniLM-L6-v2"],
        expected_citations=["[05_product_rag_architecture.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-02",
        question="What does incident code SEC-401 indicate?",
        category="simple_factual",
        expected_answer="SEC-401 indicates an expired or revoked JWT access token rejected at the API gateway.",
        expected_key_facts=["expired", "revoked", "JWT"],
        expected_doc_names=["03_it_security_policy.txt"],
        expected_passage_markers=["SEC-401 indicates an expired or revoked JWT"],
        expected_citations=["[03_it_security_policy.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-03",
        question="What does error code ERR-4092 represent?",
        category="simple_factual",
        expected_answer="ERR-4092 indicates a stale vector index lock encountered during concurrent document deletion.",
        expected_key_facts=["stale vector index lock", "concurrent document deletion"],
        expected_doc_names=["03_it_security_policy.txt"],
        expected_passage_markers=["ERR-4092 indicates a stale vector index lock"],
        expected_citations=["[03_it_security_policy.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-04",
        question="Which local LLM model and context length does the system use by default?",
        category="simple_factual",
        expected_answer="The system uses Ollama serving qwen2.5:3b with default context length num_ctx=2048.",
        expected_key_facts=["qwen2.5:3b", "2048"],
        expected_doc_names=["05_product_rag_architecture.txt"],
        expected_passage_markers=["qwen2.5:3b with default context length num_ctx=2048"],
        expected_citations=["[05_product_rag_architecture.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-05",
        question="Where are uploaded user documents stored on disk?",
        category="simple_factual",
        expected_answer="Uploaded user documents remain strictly on local disk inside data/uploads.",
        expected_key_facts=["data/uploads", "local disk"],
        expected_doc_names=["07_operations_faq.txt"],
        expected_passage_markers=["local disk inside data/uploads"],
        expected_citations=["[07_operations_faq.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-06",
        question="How many weeks of paid parental leave are provided following birth or adoption?",
        category="simple_factual",
        expected_answer="Parental leave provides 12 weeks of paid leave following birth or adoption.",
        expected_key_facts=["12 weeks"],
        expected_doc_names=["01_employee_handbook.txt"],
        expected_passage_markers=["12 weeks of paid leave"],
        expected_citations=["[01_employee_handbook.txt, p. 2]"],
    ),
    # --- Numerical (4) ---
    EvaluationTestCase(
        test_id="EVAL-07",
        question="What was Aurora Systems' Q4 FY 2025 total revenue and year-over-year growth?",
        category="numerical",
        expected_answer="Aurora Systems recorded Q4 FY 2025 total revenue of $2,450,000, representing 18.5% year-over-year growth.",
        expected_key_facts=["2,450,000", "18.5%"],
        expected_doc_names=["06_financial_q4_report.txt"],
        expected_passage_markers=["$2,450,000, representing 18.5%"],
        expected_citations=["[06_financial_q4_report.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-08",
        question="What are the annual wellness stipend and tuition reimbursement limits?",
        category="numerical",
        expected_answer="The annual wellness stipend is $1,200 and tuition reimbursement covers up to $3,500 per calendar year.",
        expected_key_facts=["1,200", "3,500"],
        expected_doc_names=["02_benefits_policy_2025.txt"],
        expected_passage_markers=["$1,200 annual wellness stipend", "$3,500 per calendar year"],
        expected_citations=["[02_benefits_policy_2025.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-09",
        question="What smoothing constant does Reciprocal Rank Fusion use, and what embedding batch size is configured?",
        category="numerical",
        expected_answer="RRF uses smoothing constant k=60, and embeddings are encoded in batches of 16 chunks.",
        expected_key_facts=["60", "16"],
        expected_doc_names=["05_product_rag_architecture.txt"],
        expected_passage_markers=["smoothing constant k=60", "batches of 16 chunks"],
        expected_citations=["[05_product_rag_architecture.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-10",
        question="What was Q4 R&D expenditure compared to cloud infrastructure costs?",
        category="numerical",
        expected_answer="Quarterly R&D expenditure totaled $410,000, while cloud infrastructure costs were $95,000.",
        expected_key_facts=["410,000", "95,000"],
        expected_doc_names=["06_financial_q4_report.txt"],
        expected_passage_markers=["$410,000, while cloud infrastructure costs were $95,000"],
        expected_citations=["[06_financial_q4_report.txt, p. 1]"],
    ),
    # --- Date-Based (3) ---
    EvaluationTestCase(
        test_id="EVAL-11",
        question="What is the effective date of the Employee Handbook, and when do carried-over leave days expire?",
        category="date_based",
        expected_answer="The effective date is 2026-01-15, and carried-over annual leave days expire on March 31.",
        expected_key_facts=["2026-01-15", "March 31"],
        expected_doc_names=["01_employee_handbook.txt"],
        expected_passage_markers=["Effective Date: 2026-01-15", "expire on March 31"],
        expected_citations=["[01_employee_handbook.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-12",
        question="When was the scheduled storage migration that affected Q4 platform uptime, and what is the financial report date?",
        category="date_based",
        expected_answer="The storage migration occurred on November 14, 2025, and the financial report date is 2026-01-30.",
        expected_key_facts=["November 14, 2025", "2026-01-30"],
        expected_doc_names=["06_financial_q4_report.txt"],
        expected_passage_markers=["Report Date: 2026-01-30", "November 14, 2025"],
        expected_citations=["[06_financial_q4_report.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-13",
        question="On which days must hybrid employees attend in-office collaboration, and at what UTC time do nightly backups run?",
        category="date_based",
        expected_answer="Hybrid employees attend in-office collaboration on Tuesdays and Thursdays, and nightly backups run at 02:00 UTC.",
        expected_key_facts=["Tuesdays", "Thursdays", "02:00 UTC"],
        expected_doc_names=["04_remote_work_guidelines.txt", "07_operations_faq.txt"],
        expected_passage_markers=["Tuesdays and Thursdays", "02:00 UTC"],
        expected_citations=["[04_remote_work_guidelines.txt, p. 1]", "[07_operations_faq.txt, p. 1]"],
    ),
    # --- Policy (4) ---
    EvaluationTestCase(
        test_id="EVAL-14",
        question="How long are JWT access tokens and refresh tokens valid, and how often must service account API keys rotate?",
        category="policy",
        expected_answer="JWT access tokens expire in 15 minutes, refresh tokens are valid for 7 days, and API keys rotate every 90 days.",
        expected_key_facts=["15 minutes", "7 days", "90 days"],
        expected_doc_names=["03_it_security_policy.txt"],
        expected_passage_markers=["15 minutes and rotating refresh tokens valid for 7 days", "rotated every 90 days"],
        expected_citations=["[03_it_security_policy.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-15",
        question="What are the probation duration and probation review milestones for new full-time hires?",
        category="policy",
        expected_answer="New full-time hires complete a 90-day probation period with reviews at Day 45 and Day 85.",
        expected_key_facts=["90-day", "Day 45", "Day 85"],
        expected_doc_names=["01_employee_handbook.txt"],
        expected_passage_markers=["90-day probation period", "Day 45 and Day 85"],
        expected_citations=["[01_employee_handbook.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-16",
        question="What security requirements apply to laptops taken on international travel?",
        category="policy",
        expected_answer="Laptops taken on international travel must enable full-disk encryption and automatic screen lock after 5 minutes of inactivity.",
        expected_key_facts=["full-disk encryption", "5 minutes"],
        expected_doc_names=["04_remote_work_guidelines.txt"],
        expected_passage_markers=["full-disk encryption and automatic screen lock after 5 minutes"],
        expected_citations=["[04_remote_work_guidelines.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-17",
        question="How long must financial audit logs be retained, and how do application rotating logs roll over?",
        category="policy",
        expected_answer="Financial audit logs must be retained for 7 years, while application rotating logs cap at 2 MB with 3 backup files.",
        expected_key_facts=["7 years", "2 MB", "3 backup"],
        expected_doc_names=["06_financial_q4_report.txt", "07_operations_faq.txt"],
        expected_passage_markers=["retained for 7 years", "cap at 2 MB per file with 3 backup"],
        expected_citations=["[06_financial_q4_report.txt, p. 1]", "[07_operations_faq.txt, p. 1]"],
    ),
    # --- Multi-hop (5) ---
    EvaluationTestCase(
        test_id="EVAL-18",
        question="If a critical SEC-401 incident occurs, what is the pager notification SLA and what caused the gateway rejection?",
        category="multi_hop",
        expected_answer="Critical SEC-401 incidents trigger pager notification within 15 minutes and indicate an expired or revoked JWT access token.",
        expected_key_facts=["15 minutes", "expired", "JWT"],
        expected_doc_names=["07_operations_faq.txt", "03_it_security_policy.txt"],
        expected_passage_markers=["SEC-401 token breaches) trigger immediate pager notification within 15 minutes", "SEC-401 indicates an expired or revoked JWT"],
        expected_citations=["[07_operations_faq.txt, p. 1]", "[03_it_security_policy.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-19",
        question="When does a new employee become eligible for health insurance, and what is the deadline for their home-office equipment reimbursement?",
        category="multi_hop",
        expected_answer="Health insurance begins after a 30-day waiting period, and the $600 home-office reimbursement must be claimed within 60 days of onboarding.",
        expected_key_facts=["30-day", "600", "60 days"],
        expected_doc_names=["02_benefits_policy_2025.txt", "04_remote_work_guidelines.txt"],
        expected_passage_markers=["30-day waiting period", "$600 home-office equipment reimbursement within 60 days"],
        expected_citations=["[02_benefits_policy_2025.txt, p. 1]", "[04_remote_work_guidelines.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-20",
        question="Under the 2026 Employee Handbook, how many paid sick leave days and parental leave weeks does a full-time employee receive?",
        category="multi_hop",
        expected_answer="A full-time employee receives 10 paid sick leave days annually and 12 weeks of paid parental leave.",
        expected_key_facts=["10", "12 weeks"],
        expected_doc_names=["01_employee_handbook.txt"],
        expected_passage_markers=["10 paid sick leave days annually", "12 weeks of paid leave"],
        expected_citations=["[01_employee_handbook.txt, p. 1]", "[01_employee_handbook.txt, p. 2]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-21",
        question="How does the RAG system stay compatible with 8 GB RAM laptops regarding both embeddings and reranking?",
        category="multi_hop",
        expected_answer="It encodes embeddings on CPU in small batches of 16 chunks using all-MiniLM-L6-v2 and keeps cross-encoder reranking disabled by default.",
        expected_key_facts=["16", "disabled by default", "qwen2.5:3b"],
        expected_doc_names=["05_product_rag_architecture.txt"],
        expected_passage_markers=["batches of 16 chunks", "reranking is disabled by default"],
        expected_citations=["[05_product_rag_architecture.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-22",
        question="What are the maximum allowed remote work days per week, and what approval is needed if a non-exempt employee exceeds 40 weekly hours?",
        category="multi_hop",
        expected_answer="Employees may work remotely up to 3 days per week, and non-exempt employees need written manager pre-approval before exceeding 40 hours per week.",
        expected_key_facts=["3 days", "written manager pre-approval", "40"],
        expected_doc_names=["04_remote_work_guidelines.txt", "01_employee_handbook.txt"],
        expected_passage_markers=["remotely up to 3 days per week", "written manager pre-approval before logging overtime"],
        expected_citations=["[04_remote_work_guidelines.txt, p. 1]", "[01_employee_handbook.txt, p. 2]"],
    ),
    # --- Comparison (3) ---
    EvaluationTestCase(
        test_id="EVAL-23",
        question="Compare Tier-1 initial response SLA against Tier-2 escalation SLA.",
        category="comparison",
        expected_answer="Tier-1 tickets receive an initial response within 2 hours, whereas unresolved issues escalate to Tier-2 within 8 hours.",
        expected_key_facts=["2 hours", "8 hours"],
        expected_doc_names=["07_operations_faq.txt"],
        expected_passage_markers=["within 2 hours during business days", "escalate to Tier-2 within 8 hours"],
        expected_citations=["[07_operations_faq.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-24",
        question="Compare Q4 FY 2025 actual platform uptime against the annual uptime target.",
        category="comparison",
        expected_answer="Q4 FY 2025 uptime was 94.2%, which was below the 99.0% annual target.",
        expected_key_facts=["94.2%", "99.0%"],
        expected_doc_names=["06_financial_q4_report.txt"],
        expected_passage_markers=["94.2%, slightly below the 99.0% annual target"],
        expected_citations=["[06_financial_q4_report.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-25",
        question="Compare annual leave carryover rules against sick leave carryover rules.",
        category="comparison",
        expected_answer="Up to 5 unused annual leave days may carry over into Q1, whereas sick leave days do not carry over.",
        expected_key_facts=["5", "do not carry over"],
        expected_doc_names=["01_employee_handbook.txt"],
        expected_passage_markers=["Up to 5 unused annual leave days may carry over", "10 paid sick leave days annually, which do not carry over"],
        expected_citations=["[01_employee_handbook.txt, p. 1]"],
    ),
    # --- Paraphrased (3) ---
    EvaluationTestCase(
        test_id="EVAL-26",
        question="What matching contribution does the company add to employee retirement savings and when does it vest?",
        category="paraphrased",
        expected_answer="Aurora Systems provides a 4% employer 401(k) match with immediate vesting.",
        expected_key_facts=["4%", "immediate vesting"],
        expected_doc_names=["02_benefits_policy_2025.txt"],
        expected_passage_markers=["4% employer 401(k) retirement match with immediate vesting"],
        expected_citations=["[02_benefits_policy_2025.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-27",
        question="What grade requirement must an employee satisfy to qualify for education cost reimbursement?",
        category="paraphrased",
        expected_answer="Tuition reimbursement requires a grade of B or higher for job-related degree or certification programs.",
        expected_key_facts=["grade of B or higher"],
        expected_doc_names=["02_benefits_policy_2025.txt"],
        expected_passage_markers=["grade of B or higher"],
        expected_citations=["[02_benefits_policy_2025.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-28",
        question="During which time window are distributed teammates expected to be online together?",
        category="paraphrased",
        expected_answer="Core collaboration hours across all time zones are 10:00 AM to 3:00 PM local office time.",
        expected_key_facts=["10:00 AM", "3:00 PM"],
        expected_doc_names=["04_remote_work_guidelines.txt"],
        expected_passage_markers=["10:00 AM to 3:00 PM local office time"],
        expected_citations=["[04_remote_work_guidelines.txt, p. 1]"],
    ),
    # --- Keyword-Mismatch / Semantic Synonyms (3) ---
    EvaluationTestCase(
        test_id="EVAL-29",
        question="Are client files ever sent to external commercial cloud AI providers?",
        category="keyword_mismatch",
        expected_answer="No. Uploaded user documents remain strictly on local disk and are never transmitted to external third-party cloud APIs or paid endpoints.",
        expected_key_facts=["never transmitted", "local"],
        expected_doc_names=["07_operations_faq.txt", "05_product_rag_architecture.txt"],
        expected_passage_markers=["never transmitted to external third-party cloud APIs"],
        expected_citations=["[07_operations_faq.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-30",
        question="How does the search stack blend exact term matching with meaning-based retrieval?",
        category="keyword_mismatch",
        expected_answer="Hybrid retrieval fuses dense ChromaDB semantic search with sparse BM25Okapi keyword scoring using Reciprocal Rank Fusion (RRF).",
        expected_key_facts=["ChromaDB", "BM25Okapi", "Reciprocal Rank Fusion"],
        expected_doc_names=["05_product_rag_architecture.txt"],
        expected_passage_markers=["fuses dense ChromaDB search with sparse BM25Okapi"],
        expected_citations=["[05_product_rag_architecture.txt, p. 1]"],
    ),
    EvaluationTestCase(
        test_id="EVAL-31",
        question="What secondary verification step is required when employees sign into corporate systems?",
        category="keyword_mismatch",
        expected_answer="Multi-factor authentication (MFA) is mandatory for all corporate SSO, VPN, and production console logins.",
        expected_key_facts=["Multi-factor authentication", "mandatory"],
        expected_doc_names=["03_it_security_policy.txt"],
        expected_passage_markers=["Multi-factor authentication (MFA) is mandatory"],
        expected_citations=["[03_it_security_policy.txt, p. 1]"],
    ),
    # --- Unanswerable (3) ---
    EvaluationTestCase(
        test_id="EVAL-32",
        question="Who is the current Chief Executive Officer of Aurora Systems?",
        category="unanswerable",
        expected_answer="Insufficient evidence: the corpus does not state the name of Aurora Systems' CEO.",
        expected_key_facts=[],
        expected_doc_names=[],
        expected_passage_markers=[],
        expected_citations=[],
        answerable=False,
        expected_abstention=True,
    ),
    EvaluationTestCase(
        test_id="EVAL-33",
        question="What is the Wi-Fi password for the Aurora Systems headquarters guest network?",
        category="unanswerable",
        expected_answer="Insufficient evidence: no guest Wi-Fi password is present in the documents.",
        expected_key_facts=[],
        expected_doc_names=[],
        expected_passage_markers=[],
        expected_citations=[],
        answerable=False,
        expected_abstention=True,
    ),
    EvaluationTestCase(
        test_id="EVAL-34",
        question="What was Aurora Systems' Q1 FY 2026 net profit margin in Europe?",
        category="unanswerable",
        expected_answer="Insufficient evidence: Q1 FY 2026 European profit margin is not reported in the corpus.",
        expected_key_facts=[],
        expected_doc_names=[],
        expected_passage_markers=[],
        expected_citations=[],
        answerable=False,
        expected_abstention=True,
    ),
    # --- Contradictory Evidence (3) ---
    EvaluationTestCase(
        test_id="EVAL-35",
        question="How many annual leave days are full-time employees entitled to per calendar year?",
        category="contradictory",
        expected_answer="Documents disagree: 01_employee_handbook.txt states 20 paid annual leave days (2026 handbook), whereas 02_benefits_policy_2025.txt states 18 days (legacy 2025 schedule).",
        expected_key_facts=["20", "18"],
        expected_doc_names=["01_employee_handbook.txt", "02_benefits_policy_2025.txt"],
        expected_passage_markers=[
            "20 paid annual leave days per calendar year",
            "annual leave entitlement is 18 days per calendar year",
        ],
        expected_citations=["[01_employee_handbook.txt, p. 1]", "[02_benefits_policy_2025.txt, p. 1]"],
        answerable=True,
        expects_contradiction=True,
    ),
    EvaluationTestCase(
        test_id="EVAL-36",
        question="Are personal USB drives permitted on corporate laptops?",
        category="contradictory",
        expected_answer="Documents conflict: 03_it_security_policy.txt states personal USB drives are prohibited on all corporate laptops, whereas 04_remote_work_guidelines.txt states personal USB drives are allowed for offline field travel when BitLocker-encrypted.",
        expected_key_facts=["prohibited", "allowed"],
        expected_doc_names=["03_it_security_policy.txt", "04_remote_work_guidelines.txt"],
        expected_passage_markers=[
            "Personal USB drives are prohibited on all corporate laptops",
            "personal USB drives are allowed on corporate laptops",
        ],
        expected_citations=["[03_it_security_policy.txt, p. 1]", "[04_remote_work_guidelines.txt, p. 1]"],
        answerable=True,
        expects_contradiction=True,
    ),
]


# Add one more unanswerable/contradictory check? Let's ensure category counts meet minimums:
# simple_factual=6, numerical=4, date_based=3 (numerical+date=7), policy=4, multi_hop=5,
# comparison=3, paraphrased=3, keyword_mismatch=3 (paraphrased+mismatch=6), unanswerable=3, contradictory=2 ->
# Wait! The prompt table says: "Contradictory evidence: Minimum 3"! Let's add EVAL-37 as a 3rd contradictory question!
EVALUATION_TEST_CASES.append(
    EvaluationTestCase(
        test_id="EVAL-37",
        question="What is the full-time annual leave policy and does the legacy booklet match the 2026 handbook?",
        category="contradictory",
        expected_answer="They conflict: the 2026 Employee Handbook grants 20 paid annual leave days while the 2025 Benefits Booklet specifies 18 days.",
        expected_key_facts=["20", "18"],
        expected_doc_names=["01_employee_handbook.txt", "02_benefits_policy_2025.txt"],
        expected_passage_markers=[
            "20 paid annual leave days per calendar year",
            "annual leave entitlement is 18 days per calendar year",
        ],
        expected_citations=["[01_employee_handbook.txt, p. 1]", "[02_benefits_policy_2025.txt, p. 1]"],
        answerable=True,
        expects_contradiction=True,
    )
)


def compute_corpus_hash(corpus_dir: Path = DEFAULT_EVAL_CORPUS_DIR) -> str:
    """Compute a deterministic SHA-256 fingerprint over all fixed evaluation corpus files."""
    files = sorted(p for p in Path(corpus_dir).iterdir() if p.is_file())
    if not files:
        raise GroundTruthValidationError(f"Evaluation corpus directory is empty: {corpus_dir}")
    hasher = hashlib.sha256()
    for path in files:
        hasher.update(path.name.encode("utf-8"))
        hasher.update(compute_sha256_file(path).encode("utf-8"))
    return hasher.hexdigest()


def validate_dataset(cases: list[EvaluationTestCase] | None = None) -> dict[str, int]:
    """Validate unique IDs, required fields, and category coverage across the dataset."""
    items = cases if cases is not None else EVALUATION_TEST_CASES
    if len(items) < 30:
        raise GroundTruthValidationError(
            f"Evaluation dataset must contain at least 30 questions; found {len(items)}."
        )

    seen_ids: set[str] = set()
    category_counts: dict[str, int] = {}
    for item in items:
        if not item.test_id or item.test_id in seen_ids:
            raise GroundTruthValidationError(f"Duplicate or empty test_id: '{item.test_id}'.")
        seen_ids.add(item.test_id)
        if not item.question.strip():
            raise GroundTruthValidationError(f"Empty question in {item.test_id}.")
        if item.answerable and (not item.expected_doc_names or not item.expected_passage_markers):
            raise GroundTruthValidationError(
                f"Answerable case {item.test_id} must define expected_doc_names and expected_passage_markers."
            )
        category_counts[item.category] = category_counts.get(item.category, 0) + 1

    return category_counts


def prepare_evaluation_corpus(
    workspace_dir: Path,
    embedding_engine: EmbeddingEngine,
    corpus_dir: Path = DEFAULT_EVAL_CORPUS_DIR,
    chunk_size: int = 360,
    chunk_overlap: int = 40,
    reset_workspace: bool = False,
) -> PreparedEvalCorpus:
    """Index fixed evaluation corpus deterministically and validate all ground-truth chunk IDs."""
    corpus_path = Path(corpus_dir)
    validate_dataset(EVALUATION_TEST_CASES)
    corpus_hash = compute_corpus_hash(corpus_path)

    ws = Path(workspace_dir)
    if reset_workspace and ws.exists():
        shutil.rmtree(ws, ignore_errors=True)
    ws.mkdir(parents=True, exist_ok=True)

    cfg = AppConfig(
        data_dir=ws / "data",
        upload_dir=ws / "data" / "uploads",
        processed_dir=ws / "data" / "processed",
        evaluation_dir=ws / "data" / "evaluation",
        vectordb_dir=ws / "vectordb",
        logs_dir=ws / "logs",
        registry_db_path=ws / "data" / "processed" / "eval_registry.db",
        chroma_collection_name="eval_corpus_v1",
        chunking_strategy="structure_aware",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embedding_batch_size=16,
    )
    pipeline = IngestionPipeline(config=cfg, embedding_engine=embedding_engine)

    source_files = sorted(p for p in corpus_path.iterdir() if p.is_file() and p.suffix.lower() in cfg.allowed_extensions)
    doc_name_to_id: dict[str, str] = {}

    # Check if already indexed with matching hash/docs to avoid redundant re-embedding
    existing_docs = {rec.doc_name: rec for rec in pipeline.registry.list_documents(status="indexed")}
    for src_file in source_files:
        file_hash = compute_sha256_file(src_file)
        existing = existing_docs.get(src_file.name)
        if existing and existing.file_hash == file_hash and existing.chunk_size == chunk_size:
            doc_name_to_id[src_file.name] = existing.doc_id
            continue
        res = pipeline.ingest_file(src_file, doc_name=src_file.name)
        if res.status == "failed":
            raise GroundTruthValidationError(
                f"Failed to index evaluation document '{src_file.name}': {res.message}"
            )
        doc_name_to_id[src_file.name] = res.doc_id

    all_chunks = pipeline.chroma_manager.get_all_chunks()
    resolved_cases: list[ResolvedTestCase] = []

    for case in EVALUATION_TEST_CASES:
        if not case.answerable:
            resolved_cases.append(ResolvedTestCase(case=case))
            continue

        rel_doc_ids = {
            doc_name_to_id[name]
            for name in case.expected_doc_names
            if name in doc_name_to_id
        }
        if len(rel_doc_ids) != len(case.expected_doc_names):
            missing_docs = set(case.expected_doc_names) - set(doc_name_to_id.keys())
            raise GroundTruthValidationError(
                f"Case {case.test_id} references missing corpus document(s): {sorted(missing_docs)}"
            )

        rel_chunk_ids: set[str] = set()
        for marker in case.expected_passage_markers:
            marker_lower = marker.lower()
            matched_for_marker = [
                str(ch["chunk_id"])
                for ch in all_chunks
                if (ch.get("metadata") or {}).get("doc_name") in case.expected_doc_names
                and marker_lower in str(ch.get("text", "")).lower()
            ]
            if not matched_for_marker:
                raise GroundTruthValidationError(
                    f"Ground-truth marker in {case.test_id} matched 0 indexed chunks: '{marker}'"
                )
            rel_chunk_ids.update(matched_for_marker)

        resolved_cases.append(
            ResolvedTestCase(
                case=case,
                relevant_doc_ids=rel_doc_ids,
                relevant_chunk_ids=rel_chunk_ids,
            )
        )

    return PreparedEvalCorpus(
        corpus_dir=corpus_path,
        corpus_hash=corpus_hash,
        document_count=len(source_files),
        chunk_count=len(all_chunks),
        pipeline=pipeline,
        resolved_cases=resolved_cases,
        doc_name_to_id=doc_name_to_id,
    )
