
import requests

from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric

from groq_judge import GroqJudge


# 1. UniAssist backend
CHAT_URL = "http://127.0.0.1:8000/chat"


# 2. Question from Academic Rules PDF
question = (
    "What are the rules and punishments for malpractice during examinations?"
)


# 3. Connect to UniAssist and get the response
response = requests.post(
    CHAT_URL,
    json={"question": question},
    timeout=120
)

response.raise_for_status()

result = response.json()


# 4. Extract generated answer
actual_output = result.get("answer")

if not actual_output:
    raise ValueError("UniAssist did not return an answer.")


# 5. Extract actual retrieved document contents
sources = result.get("sources", [])

retrieval_context = [
    source["content"]
    for source in sources
    if source.get("content")
]

if not retrieval_context:
    raise ValueError("No retrieved document content found.")


# 6. Display UniAssist results
print("\n========== UNIASSIST ANSWER ==========")
print(actual_output)

print("\n========== RETRIEVED DOCUMENTS ==========")

for index, chunk in enumerate(retrieval_context, start=1):
    print(f"\nChunk {index}:")
    print(chunk)


# 7. Create DeepEval test case
test_case = LLMTestCase(
    input=question,
    actual_output=actual_output,
    retrieval_context=retrieval_context
)


# 8. Initialize Groq Judge
judge = GroqJudge()


# 9. Faithfulness metric
metric = FaithfulnessMetric(
    threshold=0.7,
    model=judge,
    include_reason=True,
    async_mode=False
)


# 10. Evaluate
metric.measure(test_case)


# 11. Display results
print("\n========== FAITHFULNESS EVALUATION ==========")

print("Score:", metric.score)
print("Reason:", metric.reason)
print("Passed:", metric.is_successful())
