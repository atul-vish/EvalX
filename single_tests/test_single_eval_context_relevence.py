from deepeval.metrics import ContextualRelevancyMetric
from deepeval.test_case import LLMTestCase

test_case = LLMTestCase(
    input="Where do penguins live?",
    actual_output="Penguins live in the southern hemisphere and sometime in my home and sleep with me in night.",
    retrieval_context=[
        "Penguins are flightless seabirds that are specially adapted for life in the Southern Hemisphere."
    ],
)

metric = ContextualRelevancyMetric(threshold=0.7)

metric.measure(test_case)

print("Score: ", metric.score)
print("Reason: ", metric.reason)
print("Passes", metric.is_successful)
