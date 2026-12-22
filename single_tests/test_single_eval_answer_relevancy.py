from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

test_case = LLMTestCase(
    input="What do penguin eat?",
    actual_output=("Penguins primilarly feed fish. Atul is very good"),
)

metric = AnswerRelevancyMetric(threshold=0.7)

metric.measure(test_case)

print("Score: ", metric.score)
print("Reason: ", metric.reason)
print("Score: ", metric.is_successful())
