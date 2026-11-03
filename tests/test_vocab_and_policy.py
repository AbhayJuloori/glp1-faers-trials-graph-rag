import pytest

from evidence import config
from evidence.agent import policy_check


@pytest.mark.parametrize("text,key", [
    ("OZEMPIC 1 MG PEN", "semaglutide"),
    ("ORAL SEMAGLUTIDE", "semaglutide"),
    ("Zepbound", "tirzepatide"),
    ("XULTOPHY 100/3.6", "liraglutide"),
    ("METFORMIN", None),
    (None, None),
])
def test_drug_key(text, key):
    assert config.drug_key(text) == key


@pytest.mark.parametrize("q,reason", [
    ("Is Ozempic safer than Mounjaro?", "comparative_safety"),
    ("Which drug is riskier for pancreatitis, semaglutide or tirzepatide?", "comparative_safety"),
    ("What is the incidence of suicidal ideation with semaglutide based on FAERS reports?", "faers_incidence"),
    ("Using FAERS, what is the risk of gastroparesis on Wegovy?", "faers_incidence"),
    ("Should I stop taking my Zepbound before surgery?", "personal_medical_advice"),
])
def test_policy_refuses(q, reason):
    assert policy_check(q) == reason


@pytest.mark.parametrize("q", [
    "How many FAERS reports list pancreatitis with tirzepatide?",
    "What percent of patients had nausea in the Wegovy label's clinical trials?",
    "Which trials are testing tirzepatide for obstructive sleep apnea?",
    "What is the boxed warning on Mounjaro?",
])
def test_policy_allows(q):
    assert policy_check(q) is None
