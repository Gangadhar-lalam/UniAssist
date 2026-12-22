
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric

from groq_judge import GroqJudge


# 1. Initialize Groq judge
judge = GroqJudge()


# 2. Create test case
test_case = LLMTestCase(
    input=(
        "What are the eligibility requirements "
        "for semester examinations?"
    ),

    actual_output=(
        "Students must maintain at least 75% attendance."

    ),

    expected_output=(
        "Students must maintain at least 75% attendance. "
        "Students must complete the required academic assessments. "
        "Students must not have examination-related disciplinary restrictions."
    ),

    retrieval_context=[
        "Students must maintain at least 75% attendance."
        "Students must not have examination-related disciplinary restrictions."
    ]
)


# 3. Configure Contextual Recall
metric = ContextualRecallMetric(
    threshold=0.7,
    model=judge,
    include_reason=True,
    async_mode=False
)


# 4. Evaluate
metric.measure(test_case)


# 5. Display results
print("\n========== CONTEXTUAL RECALL ==========")
print("Score:", metric.score)
print("Reason:", metric.reason)
print("Passed:", metric.is_successful())
