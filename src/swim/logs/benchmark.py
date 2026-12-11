"""What the SWIM benchmark is tracked and logged as."""

BENCHMARK = "benchmark"

HEADS = "heads"

PROTOCOLS = {"probe": "attentive-probe", "fine-tune": "fine-tune"}

VALIDATION_KEY = "{protocol}/{share}/validation/{target}/{metric}"

TEST_KEY = BENCHMARK + "/{protocol}/{share}/test/{target}/{metric}"
