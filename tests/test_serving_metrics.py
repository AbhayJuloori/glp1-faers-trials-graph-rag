import pandas as pd
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from evidence.agent import token_totals
from evidence.evaluate import summarize


def test_token_totals_sum_every_model_call():
    msgs = [AIMessage("a", usage_metadata={"input_tokens": 100, "output_tokens": 7, "total_tokens": 107},
                      response_metadata={"model_name": "fake"}),
            AIMessage("b", usage_metadata={"input_tokens": 250, "output_tokens": 30, "total_tokens": 280},
                      response_metadata={"model_name": "fake"})]
    llm = GenericFakeChatModel(messages=iter(msgs))
    usage = UsageMetadataCallbackHandler()
    llm.invoke("q1", config={"callbacks": [usage]})
    llm.invoke("q2", config={"callbacks": [usage]})
    assert token_totals(usage.usage_metadata) == {"prompt_tokens": 350, "completion_tokens": 37}


def test_token_totals_no_model_call():
    assert token_totals({}) == {"prompt_tokens": 0, "completion_tokens": 0}


def test_summary_reports_p95_and_tokens():
    df = pd.DataFrame({"id": [f"q{i}" for i in range(20)], "type": ["trial"] * 20,
                       "seconds": [float(i + 1) for i in range(20)],
                       "prompt_tokens": [1000] * 20, "completion_tokens": [50] * 20})
    s = summarize(df)
    assert s["median_seconds"] == 10.5
    assert s["p95_seconds"] == 19.05
    assert s["mean_prompt_tokens"] == 1000 and s["mean_completion_tokens"] == 50


def test_summary_without_token_columns():  # results saved before token logging
    df = pd.DataFrame({"id": ["q1", "q2"], "type": ["trial", "trial"], "seconds": [1.0, 3.0]})
    s = summarize(df)
    assert s["p95_seconds"] == 2.9 and s["mean_prompt_tokens"] is None
