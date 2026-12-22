
import requests

from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric

from groq_judge import GroqJudge


# 1. Connect to UniAssist API
CHAT_URL = "http://127.0.0.1:8000/chat"

# 2. Give one question
question = (
     "What is the government's contribution towards student fees?"
)


# 3. Get the actual answer from UniAssist
response = requests.post(
    CHAT_URL,
    json={"question": question},
    timeout=120
)

response.raise_for_status()

result = response.json()
actual_output = result.get("answer")

if not actual_output:
    raise ValueError(
        f"UniAssist did not return an answer. Response: {result}"
    )

print("\n========== UNIASSIST ANSWER ==========")
print(actual_output)


# 4. Create DeepEval test case
test_case = LLMTestCase(
    input=question,
    actual_output=actual_output
)


# 5. Initialize Groq judge
judge = GroqJudge()


# 6. Initialize one evaluation metric
metric = AnswerRelevancyMetric(
    threshold=0.7,
    model=judge,
    include_reason=True,
    async_mode=False
)


# 7. Evaluate one test case
metric.measure(test_case)


# 8. Display evaluation results
print("\n========== ANSWER RELEVANCY ==========")
print("Score:", metric.score)
print("Reason:", metric.reason)
print("Passed:", metric.is_successful())
