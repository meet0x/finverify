import asyncio
import json
import logging
import re
import time
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import httpx
import redis.asyncio as redis

logger = logging.getLogger(__name__)

def parse_period(period: str) -> Optional[Tuple[str, Optional[str]]]:
    """Split a filing period such as 2025, FY2025, 2025-Q4 or Q42025 into (year, quarter)."""
    match = re.fullmatch(r"(\d{4})-?(Q[1-4]|FY)?", period) or re.fullmatch(r"(Q[1-4]|FY)(\d{4})", period)
    if match is None:
        return None
    first, second = match.groups()
    year, part = (first, second) if first.isdigit() else (second, first)
    return year, None if part == "FY" else part


def _covers_period(fact: Dict[str, Any], quarterly: bool) -> bool:
    """True for point-in-time facts and for durations of one quarter or one fiscal year."""
    if "start" not in fact:
        return True
    days = (date.fromisoformat(fact["end"]) - date.fromisoformat(fact["start"])).days
    return 80 <= days <= 100 if quarterly else 340 <= days <= 380


class RateLimiter:
    """Token bucket rate limiter enforcing a maximum number of requests per second."""
    
    def __init__(self, rate: int = 10, per: float = 1.0):
        self.rate = rate
        self.per = per
        self.tokens = float(rate)
        self.last_update = time.monotonic()
        self.lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait if necessary before allowing a request."""
        async with self.lock:
            while self.tokens < 1.0:
                now = time.monotonic()
                elapsed = now - self.last_update
                self.tokens = min(float(self.rate), self.tokens + elapsed * (self.rate / self.per))
                self.last_update = now
                if self.tokens < 1.0:
                    await asyncio.sleep(0.1)
            self.tokens -= 1.0


class EdgarClient:
    """Client for SEC EDGAR API with rate limiting and Redis caching."""
    
    def __init__(self, user_agent: str, redis_host: str = 'redis', redis_port: int = 6379, cache_ttl: int = 86400):
        self.user_agent = user_agent
        self.client = httpx.AsyncClient(headers={"User-Agent": self.user_agent})
        self.redis = redis.Redis(host=redis_host, port=redis_port, decode_responses=True)
        self.cache_ttl = cache_ttl
        self.rate_limiter = RateLimiter(rate=10, per=1.0)
        self.base_url = "https://data.sec.gov/api/xbrl/companyfacts"

    async def get_company_facts(self, cik: str) -> dict:
        """Fetch company facts from SEC EDGAR API, caching the result in Redis."""
        cik_padded = str(cik).zfill(10)
        cache_key = f"edgar:companyfacts:{cik_padded}"
        
        cached_data = await self.redis.get(cache_key)
        if cached_data:
            return json.loads(cached_data)

        url = f"{self.base_url}/CIK{cik_padded}.json"
        
        await self.rate_limiter.acquire()
        response = await self.client.get(url)
        response.raise_for_status()
        
        data = response.json()
        await self.redis.setex(cache_key, self.cache_ttl, json.dumps(data))
        return data

    async def get_xbrl_value(self, cik: str, taxonomy: str, tag: str, period: str, form_type: str) -> Optional[float]:
        """Look up a specific XBRL value from company facts."""
        try:
            facts = await self.get_company_facts(cik)
            gaap = facts.get("facts", {}).get(taxonomy, {})
            parsed = parse_period(period)
            if parsed is None:
                return None
            year, quarter = parsed
            # A 10-K reports Q4 balances under fp=FY; Q4 flows need a three-month fact.
            fiscal_period = "FY" if quarter in (None, "Q4") and form_type == "10-K" else quarter or "FY"

            def in_filing(concept: str) -> List[Dict[str, Any]]:
                units = gaap.get(concept, {}).get("units", {})
                return [
                    fact
                    for unit in ("USD", "USD/shares", "shares")
                    for fact in units.get(unit, [])
                    if fact.get("form") == form_type
                    and str(fact.get("fy")) == year
                    and fact.get("fp") == fiscal_period
                ]

            # fy/fp describe the filing, so prior-period comparatives share them.
            # The latest balance sheet date identifies the current period.
            period_end = max((fact["end"] for fact in in_filing("Assets")), default=None)
            if period_end is None:
                return None
            matches = [
                fact for fact in in_filing(tag)
                if fact["end"] == period_end and _covers_period(fact, quarterly=quarter is not None)
            ]
            if matches:
                return float(max(matches, key=lambda fact: fact.get("filed", ""))["val"])
            return None
        except Exception as e:
            logger.error(f"Error extracting XBRL value: {e}")
            return None

    def _map_input_to_xbrl_tags(self, input_name: str) -> List[Tuple[str, str]]:
        """Map common financial input names to XBRL taxonomy:tag pairs."""
        input_name = input_name.lower().strip()
        # SymbolicReExecutor input names -> descriptive names
        aliases = {
            "rev": "revenue",
            "cogs": "cost_of_goods_sold",
            "opex": "operating_expenses",
            "shares": "weighted_shares_basic",
            "diluted_shares": "shares_outstanding_diluted",
            "eps": "eps_diluted",
            "total_equity": "stockholders_equity",
        }
        input_name = aliases.get(input_name, input_name)
        mapping = {
            "revenue": [("us-gaap", "Revenues"), ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax")],
            "cost_of_goods_sold": [("us-gaap", "CostOfRevenue"), ("us-gaap", "CostOfGoodsAndServicesSold"), ("us-gaap", "CostOfGoodsSold")],
            "operating_expenses": [("us-gaap", "OperatingExpenses")],
            "weighted_shares_basic": [("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic")],
            "net_income": [("us-gaap", "NetIncomeLoss")],
            "total_assets": [("us-gaap", "Assets")],
            "total_liabilities": [("us-gaap", "Liabilities")],
            "stockholders_equity": [("us-gaap", "StockholdersEquity")],
            "operating_income": [("us-gaap", "OperatingIncomeLoss")],
            "gross_profit": [("us-gaap", "GrossProfit")],
            "eps_basic": [("us-gaap", "EarningsPerShareBasic")],
            "eps_diluted": [("us-gaap", "EarningsPerShareDiluted")],
            "total_debt": [("us-gaap", "DebtAndCapitalLeaseObligations"), ("us-gaap", "LongTermDebt")],
            "current_assets": [("us-gaap", "AssetsCurrent")],
            "current_liabilities": [("us-gaap", "LiabilitiesCurrent")],
            "interest_expense": [("us-gaap", "InterestExpense")],
            "ebit": [("us-gaap", "OperatingIncomeLoss")],  # Approximation if EBIT tag not present
            "shares_outstanding": [("us-gaap", "CommonStockSharesOutstanding")],
            "shares_outstanding_diluted": [("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding")]
        }
        return mapping.get(input_name, [])

    async def resolve_claim_sources(self, cik: str, period: str, form_type: str, inputs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Resolve claim sources by looking up EDGAR XBRL values for each input."""
        resolved_inputs = []
        
        for input_item in inputs:
            input_name = input_item.get("name", "")
            tags = self._map_input_to_xbrl_tags(input_name)
            
            resolved_value = None
            resolved_uri = None
            source_not_found = True
            
            for taxonomy, tag in tags:
                val = await self.get_xbrl_value(cik, taxonomy, tag, period, form_type)
                if val is not None:
                    resolved_value = val
                    resolved_uri = f"edgar://CIK{cik}/{form_type}/{period}#{taxonomy}:{tag}"
                    source_not_found = False
                    break
            
            input_item["resolved_value"] = resolved_value
            input_item["source_uri"] = resolved_uri
            input_item["source_not_found"] = source_not_found
            resolved_inputs.append(input_item)
            
        return resolved_inputs

    async def close(self) -> None:
        """Close HTTP client and Redis connection."""
        await self.client.aclose()
        await self.redis.aclose()
