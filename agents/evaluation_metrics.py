"""Transparent finite-sample benchmark summaries; no semantic accuracy inference."""
from collections import Counter
from math import ceil, isfinite
from statistics import median


def summarize_runs(rows):
    durations = [r['latency_seconds'] for r in rows]
    if any(type(t) not in (int, float) or not isfinite(t) or t < 0 for t in durations):
        raise ValueError('Latency must be finite and nonnegative')
    durations.sort()
    passed = sum(r.get('passed') is True for r in rows)
    def latency(values):
        values=sorted(values)
        return dict(median=median(values) if values else None,
            p95=values[ceil(.95*len(values))-1] if values else None,
            minimum=min(values) if values else None, maximum=max(values) if values else None)
    statuses = Counter(r.get('response', {}).get('status', 'error') for r in rows)
    return dict(attempted=len(rows), passed=passed,
        pass_rate=passed / len(rows) if rows else None,
        response_status_counts=dict(statuses),latency_seconds=latency(durations),
        latency_by_status={status:latency([r['latency_seconds'] for r in rows
            if r.get('response', {}).get('status','error')==status]) for status in statuses},
        percentile_method='nearest-rank; all attempts including failures; small samples are descriptive')
