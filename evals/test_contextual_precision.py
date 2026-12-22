
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualPrecisionMetric

from groq_judge import GroqJudge


# 1. Initialize your Groq judge
judge = GroqJudge()


# 2. Create a test case
test_case = LLMTestCase(
    input="What is the minimum attendance required to write semester examinations?",

    actual_output=(
        "Students must maintain at least 75% attendance "
        "to be eligible for semester examinations."
    ),

    expected_output=(
        "Students must maintain a minimum of 75% attendance "
        "to be eligible for semester examinations."
    ),

    retrieval_context=[

        # Relevant document
        "Students must maintain at least 75% attendance "
        "to be eligible for semester examinations.",

        # Irrelevant document
        "Students must follow hostel rules and maintain discipline.",

        # Relevant document
        "Students with less than 75% attendance are not eligible "
        "to appear for semester examinations."

        # Irrelevant document
        "Scholarship eligibility depends on academic performance.",
]
)


# 3. Configure Contextual Precision
metric = ContextualPrecisionMetric(
    threshold=0.7,
    model=judge,
    include_reason=True,
    async_mode=False
)


# 4. Evaluate
metric.measure(test_case)


# 5. Display results
print("\n========== CONTEXTUAL PRECISION ==========")
print("Score:", metric.score)
print("Reason:", metric.reason)
print("Passed:", metric.is_successful())
