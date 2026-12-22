
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import GEval

from groq_judge import GroqJudge


# 1. Initialize Groq judge
judge = GroqJudge()


# 2. Create one test case
test_case = LLMTestCase(
    input=(
        "What is the minimum attendance required "
        "for semester examinations?"
    ),

    actual_output=(
        "Students must maintain at least 75% attendance "
        "to be eligible for semester examinations."
    ),

    expected_output=(
        "Students must maintain at least 75% attendance "
        "to be eligible for semester examinations."
    )
)


# 3. Define Answer Correctness using G-Eval
metric = GEval(
    name="Answer Correctness",

    evaluation_params=[
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT
    ],

    evaluation_steps=[
        "Compare the actual answer with the expected answer.",
        "Check whether the factual information is correct.",
        "Identify contradictions in important details such as "
        "percentages, dates, amounts and eligibility conditions.",
        "Penalize missing important information.",
        "Allow different wording when the meaning is equivalent."
    ],

    threshold=0.7,
    model=judge,
    async_mode=False
)


# 4. Evaluate
metric.measure(test_case)


# 5. Display results
print("\n========== ANSWER CORRECTNESS ==========")
print("Score:", metric.score)
print("Reason:", metric.reason)
print("Passed:", metric.is_successful())
