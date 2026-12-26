"""
EDGAR grounding tests: claims must be checked against the filing's own XBRL facts.

FACTS is a subset of Apple's public SEC company facts (CIK 0000320193) for the
FY2025 10-K and the Q2 FY2025 10-Q. Filings repeat prior-period figures under
the same fy/fp, so the comparatives are kept on purpose.
"""
from types import SimpleNamespace

import pytest
from temporalio.testing import ActivityEnvironment

from src.extractor.claim_extractor import ClaimExtractor
from src.ingestion.edgar_client import EdgarClient
from src.workflows import activities, verify_workflow

REVENUE = "RevenueFromContractWithCustomerExcludingAssessedTax"
COGS = "CostOfGoodsAndServicesSold"
CIK = "0000320193"


def _fact(start, end, val, fp, form, filed):
    fact = {"end": end, "val": val, "fy": 2025, "fp": fp, "form": form, "filed": filed}
    return {"start": start, **fact} if start else fact


def _annual(*rows):
    return [_fact(s, e, v, "FY", "10-K", "2025-10-31") for s, e, v in rows]


def _q2(*rows):
    return [_fact(s, e, v, "Q2", "10-Q", "2025-05-02") for s, e, v in rows]


FACTS = {"facts": {"us-gaap": {
    "Assets": {"units": {"USD": _annual(
        (None, "2024-09-28", 364980000000), (None, "2025-09-27", 359241000000),
    ) + _q2((None, "2024-09-28", 364980000000), (None, "2025-03-29", 331233000000))}},
    REVENUE: {"units": {"USD": _annual(
        ("2022-09-25", "2023-09-30", 383285000000),
        ("2023-10-01", "2024-09-28", 391035000000),
        ("2024-09-29", "2025-09-27", 416161000000),
    ) + _q2(
        ("2023-12-31", "2024-03-30", 90753000000),
        ("2024-09-29", "2025-03-29", 219659000000),
        ("2024-12-29", "2025-03-29", 95359000000),
    )}},
    COGS: {"units": {"USD": _annual(
        ("2022-09-25", "2023-09-30", 214137000000),
        ("2023-10-01", "2024-09-28", 210352000000),
        ("2024-09-29", "2025-09-27", 220960000000),
    ) + _q2(
        ("2023-12-31", "2024-03-30", 48482000000),
        ("2024-09-29", "2025-03-29", 116517000000),
        ("2024-12-29", "2025-03-29", 50492000000),
    )}},
    # Only a prior-year figure: must never stand in for the current period.
    "InterestExpense": {"units": {"USD": _annual(("2022-09-25", "2023-09-30", 3933000000))}},
}}}


@pytest.fixture
def edgar(monkeypatch):
    async def facts(self, cik):
        return FACTS

    monkeypatch.setattr(EdgarClient, "get_company_facts", facts)
    return EdgarClient(user_agent="FinVerify-Test/1.0", redis_host="localhost")


async def _resolve(client, name, period, form="10-K"):
    [item] = await client.resolve_claim_sources(CIK, period, form, [{"name": name, "value": 1.0}])
    return item["resolved_value"]


@pytest.mark.parametrize("period", ["2025", "FY2025", "2025-FY"])
async def test_annual_period_formats_use_current_year_not_comparatives(edgar, period):
    assert await _resolve(edgar, "rev", period) == 416161000000
    assert await _resolve(edgar, "cogs", period) == 220960000000


@pytest.mark.parametrize("period", ["2025-Q2", "2025Q2", "Q22025"])
async def test_quarter_uses_three_month_figure_not_year_to_date(edgar, period):
    assert await _resolve(edgar, "rev", period, "10-Q") == 95359000000


async def test_fourth_quarter_never_falls_back_to_annual_total(edgar):
    assert await _resolve(edgar, "rev", "2025-Q4") is None


async def test_prior_year_only_tag_is_not_found(edgar):
    assert await _resolve(edgar, "interest_expense", "2025") is None


@pytest.mark.parametrize("operation_input", [
    "rev", "cogs", "opex", "net_income", "shares", "diluted_shares", "eps", "total_debt",
    "total_equity", "current_assets", "current_liabilities", "ebit", "interest_expense",
])
def test_every_engine_input_with_a_filing_source_is_mapped(operation_input):
    client = EdgarClient(user_agent="FinVerify-Test/1.0", redis_host="localhost")
    assert client._map_input_to_xbrl_tags(operation_input)


async def _verify(text, period="2025", form="10-K"):
    [claim] = ClaimExtractor().extract_claims(text, CIK, period, form)
    env = ActivityEnvironment()
    sourced = await env.run(activities.link_edgar_source_activity, claim, CIK, period, form)
    return sourced, await env.run(activities.symbolic_reexecute_activity, sourced)


async def test_claim_matching_sec_values_passes_with_sources(edgar):
    sourced, result = await _verify(
        "Gross margin was 46.91% on revenue of $416.161B and cost of goods sold of $220.96B.")
    assert result["status"] == "pass"
    assert [ref.split("#")[1] for ref in sourced["source_refs"]] == [f"us-gaap:{REVENUE}", f"us-gaap:{COGS}"]


async def test_self_consistent_claim_with_wrong_figures_fails(edgar):
    _, result = await _verify(
        "Gross margin was 60.0% on revenue of $500B and cost of goods sold of $200B.")
    assert result["status"] == "fail"
    assert result["computed_value"] == pytest.approx(0.46905, abs=1e-4)


async def test_unsourced_inputs_cannot_earn_a_clean_pass(edgar):
    _, result = await _verify(
        "Gross margin was 60.0% on revenue of $500B and cost of goods sold of $200B.", period="2019")
    assert result["status"] == "pass_with_warning"
    assert any(step["source_reference"] == "Not in SEC EDGAR" for step in result["discrepancy_trace"])


async def test_edgar_outage_cannot_earn_a_clean_pass(monkeypatch):
    async def down(self, **kwargs):
        raise ConnectionError("EDGAR unavailable")

    monkeypatch.setattr(EdgarClient, "resolve_claim_sources", down)
    _, result = await _verify(
        "Gross margin was 60.0% on revenue of $500B and cost of goods sold of $200B.")
    assert result["status"] == "pass_with_warning"


async def test_workflow_signs_the_sourced_claim(monkeypatch):
    signed = []

    async def execute(fn, args, **kwargs):
        name = fn.__name__
        if name == "extract_claims_activity":
            return [{"claim_id": "c1"}]
        if name == "link_edgar_source_activity":
            return {**args[0], "source_refs": ["edgar://x"]}
        if name == "sign_certificate_activity":
            signed.append(args[0])
        return {}

    monkeypatch.setattr(verify_workflow, "workflow", SimpleNamespace(execute_activity=execute))
    await verify_workflow.VerifyReportWorkflow().run(verify_workflow.VerifyReportInput(
        content="x", content_format="text", filing_cik=CIK, filing_period="2025",
        form_type="10-K", report_id="r"))
    assert signed[0]["source_refs"] == ["edgar://x"]
