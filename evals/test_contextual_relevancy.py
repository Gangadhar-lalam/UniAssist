
import requests

from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRelevancyMetric

from groq_judge import GroqJudge

CHAT_URL = "http://127.0.0.1:8000/chat"

question = (
    "What is the minimum attendance required "
    "to appear for end-semester examinations?"
)

response = requests.post(
    CHAT_URL,
    json={"question": question},
    timeout=120
)

response.raise_for_status()
result = response.json()

actual_output = result.get("answer")
sources = result.get("sources", [])

retrieval_context = [
    source["content"]
    for source in sources
    if source.get("content")
]


print("\n========== RETRIEVAL ANALYSIS ==========")

for index, source in enumerate(sources, start=1):
    print(f"\n{'=' * 50}")
    print(f"Rank: {index}")
    print("Document:", source.get("document_name"))
    print("Pages:", source.get("page_numbers"))
    print("Similarity:", source.get("similarity"))
    print("Content:", source.get("content"))


if not actual_output or not retrieval_context:
    raise ValueError("Answer or retrieval context is missing.")

test_case = LLMTestCase(
    input=question,
    actual_output=actual_output,
    retrieval_context=retrieval_context
)

judge = GroqJudge()

metric = ContextualRelevancyMetric(
    threshold=0.7,
    model=judge,
    include_reason=True,
    async_mode=False
)

metric.measure(test_case)

print("\n========== CONTEXTUAL RELEVANCY ==========")
print("Score:", metric.score)
print("Reason:", metric.reason)
print("Passed:", metric.is_successful())
