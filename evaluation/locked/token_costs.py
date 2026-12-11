"""Token counts and estimated standard-tier API charges, per request and per work order."""
import json
from pathlib import Path


def tally(folder):
    actual = dict(input_tokens=0, cached_input_tokens=0, cache_write_30m_tokens=0,
                  cache_write_12h_tokens=0, output_tokens=0, reasoning_tokens=0, total_tokens=0)
    shared = actual.copy()
    usd = shared_usd = 0.
    calls = attempts = reused = reset_reuses = 0
    unknown = []
    sources = []
    for path in sorted(Path(folder).glob("api_*/receipt.json")):
        receipt=json.loads(path.read_text())
        replay="shared_from" in receipt
        bucket=shared if replay else actual
        usage=receipt.get("reference_usage" if replay else "usage") or {}
        details=usage.get("input_tokens_details") or {}
        writes=details.get("cache_write_tokens_details") or {}
        bucket["input_tokens"]+=usage.get("input_tokens",0)
        bucket["cached_input_tokens"]+=details.get("cached_tokens",0)
        bucket["cache_write_30m_tokens"]+=writes.get("ttl_30m_tokens",0)
        bucket["cache_write_12h_tokens"]+=writes.get("ttl_12h_tokens",0)
        bucket["output_tokens"]+=usage.get("output_tokens",0)
        bucket["reasoning_tokens"]+=(usage.get("output_tokens_details") or {}).get("reasoning_tokens",0)
        bucket["total_tokens"]+=usage.get("total_tokens",0)
        if replay:
            reused+=1
            reset_reuses+=int(receipt.get("shared_decision",0)==0)
            shared_usd+=receipt.get("reference_usd",0)
            sources.append(receipt["shared_from"])
        else:
            calls+=1
            attempts+=len(receipt.get("attempts",[]))
            usd+=receipt.get("estimate_usd",0.)
            if not usage and receipt.get("error"): unknown.append(path.parent.name)
    return dict(actual_api_requests=calls,http_attempts=attempts,shared_reset_reuses=reset_reuses,matched_observation_reuses=reused,
                **actual,actual_estimated_usd=round(usd,7),
                standalone_equivalent_tokens={k:n+shared[k] for k,n in actual.items()},
                standalone_equivalent_estimated_usd=round(usd+shared_usd,7),
                reused_response_sources=sources,unpriced_error_receipts=unknown,
                pricing_url="https://developers.openai.com/api/docs/pricing")


def write_order_cost(folder):
    folder=Path(folder)
    result=tally(folder)
    (folder/"token_cost.json").write_text(json.dumps(result,indent=2)+"\n")
    return result
