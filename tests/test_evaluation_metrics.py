import pytest


def test_latency_summary_keeps_failures_in_denominator():
    from agents.evaluation_metrics import summarize_runs
    rows = [dict(latency_seconds=t, passed=ok, response={'status':status})
            for t,ok,status in [(1,True,'answered'), (2,False,'answered'), (9,False,'error')]]
    report = summarize_runs(rows)
    assert report['attempted'] == 3
    assert report['passed'] == 1
    assert report['pass_rate'] == pytest.approx(1/3)
    assert report['latency_seconds']['median'] == 2
    assert report['latency_seconds']['p95'] == 9
    assert report['response_status_counts'] == {'answered':2, 'error':1}
    assert report['latency_by_status']['answered']['median'] == 1.5
    assert report['latency_by_status']['error']['median'] == 9


def test_empty_benchmark_does_not_claim_perfect_score():
    from agents.evaluation_metrics import summarize_runs
    assert summarize_runs([])['pass_rate'] is None
    assert summarize_runs([])['latency_seconds']['median'] is None


@pytest.mark.parametrize('value', [-1, float('nan'), float('inf')])
def test_invalid_latency_is_rejected(value):
    from agents.evaluation_metrics import summarize_runs
    with pytest.raises(ValueError):
        summarize_runs([dict(latency_seconds=value,passed=True,response={})])
