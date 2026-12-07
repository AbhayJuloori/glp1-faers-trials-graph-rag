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


class ToolCallingFake(GenericFakeChatModel):
    """Scripted chat model that accepts bind_tools and structured output, like ChatOllama."""

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        from langchain_core.runnables import RunnableLambda

        return self | RunnableLambda(lambda m: schema.model_validate_json(m.content))


def test_agent_counts_tokens_across_tool_rounds_and_final_answer(export_dir):
    from evidence.agent import EvidenceAgent
    from evidence.tools import Toolbox

    meta = {"model_name": "fake"}
    script = [
        AIMessage("", tool_calls=[{"name": "adverse_event_counts", "id": "c1",
                                   "args": {"drug": "semaglutide", "reaction": "nausea"}}],
                  usage_metadata={"input_tokens": 900, "output_tokens": 20, "total_tokens": 920},
                  response_metadata=meta),
        AIMessage("Two reports.", usage_metadata={"input_tokens": 1200, "output_tokens": 10, "total_tokens": 1210},
                  response_metadata=meta),
        AIMessage('{"answer": "2 reports list nausea.", "citations": []}',
                  usage_metadata={"input_tokens": 1300, "output_tokens": 15, "total_tokens": 1315},
                  response_metadata=meta),
    ]
    agent = EvidenceAgent(Toolbox(), llm=ToolCallingFake(messages=iter(script)))
    res = agent.ask("How many FAERS reports list nausea with semaglutide?")
    assert [c["name"] for c in res["tool_calls"]] == ["adverse_event_counts"]
    assert res["answer"] == "2 reports list nausea."
    assert (res["prompt_tokens"], res["completion_tokens"]) == (3400, 45)


def test_refusal_makes_no_model_call():
    from evidence.agent import EvidenceAgent
    from evidence.tools import Toolbox

    agent = EvidenceAgent(Toolbox(), llm=ToolCallingFake(messages=iter([])))
    res = agent.ask("Is semaglutide safer than tirzepatide?")
    assert res["refused"] and (res["prompt_tokens"], res["completion_tokens"]) == (0, 0)


def test_failed_question_keeps_tokens_spent_before_the_error(export_dir):
    from evidence.agent import EvidenceAgent, token_totals
    from evidence.tools import Toolbox

    meta = {"model_name": "fake"}
    script = [AIMessage("", tool_calls=[{"name": "adverse_event_counts", "id": "c1",
                                         "args": {"drug": "semaglutide", "reaction": "nausea"}}],
                        usage_metadata={"input_tokens": 900, "output_tokens": 20, "total_tokens": 920},
                        response_metadata=meta)]  # script runs out: the next model call raises
    agent = EvidenceAgent(Toolbox(), llm=ToolCallingFake(messages=iter(script)))
    try:
        agent.ask("How many FAERS reports list nausea with semaglutide?")
    except Exception:
        pass
    assert token_totals(agent.last_usage.usage_metadata) == {"prompt_tokens": 900, "completion_tokens": 20}


def test_report_lists_serving_per_question(tmp_path):
    from evidence.report import serving_per_question

    csv = tmp_path / "agent_per_question.csv"
    pd.DataFrame({"id": ["q1", "q2"], "type": ["trial", "count"], "seconds": [3.0, None]}).to_csv(csv, index=False)
    rows = serving_per_question(csv)
    assert rows == [{"id": "q1", "type": "trial", "seconds": 3.0, "prompt_tokens": None, "completion_tokens": None},
                    {"id": "q2", "type": "count", "seconds": None, "prompt_tokens": None, "completion_tokens": None}]


def _tokens_df():
    return pd.DataFrame({"id": ["q1", "q2"], "type": ["trial", "count"], "seconds": [1.0, 2.0],
                         "prompt_tokens": [3_000_000, 1_000_000], "completion_tokens": [100_000, None]})


def test_ollama_run_costs_nothing(monkeypatch):
    from evidence import config

    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    c = summarize(_tokens_df())["cost"]
    assert c["total_usd"] == 0.0 and c["usd_per_mtok"] == {"prompt": 0.0, "completion": 0.0}


def test_api_run_cost_uses_configured_prices(monkeypatch):
    from evidence import config

    monkeypatch.setattr(config, "LLM_PROVIDER", "openai_compatible")
    monkeypatch.setattr(config, "LLM_PRICE_PROMPT_PER_MTOK", "0.15")
    monkeypatch.setattr(config, "LLM_PRICE_COMPLETION_PER_MTOK", "0.60")
    c = summarize(_tokens_df())["cost"]
    assert c["usd_per_mtok"] == {"prompt": 0.15, "completion": 0.6}
    assert c["total_usd"] == 0.66 and c["usd_per_question"] == 0.33  # 4M x 0.15 + 0.1M x 0.60


def test_api_run_without_prices_reports_unknown_cost(monkeypatch):
    from evidence import config

    monkeypatch.setattr(config, "LLM_PROVIDER", "openai_compatible")
    monkeypatch.setattr(config, "LLM_PRICE_PROMPT_PER_MTOK", None)
    c = summarize(_tokens_df())["cost"]
    assert c["usd_per_mtok"] is None and c["total_usd"] is None


def test_cost_unknown_for_results_without_tokens(monkeypatch):
    from evidence import config

    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    df = pd.DataFrame({"id": ["q1"], "type": ["trial"], "seconds": [1.0]})
    assert summarize(df)["cost"]["total_usd"] is None
