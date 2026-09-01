from reqmorph.evaluate import run_evaluation


def test_evaluation_report_shapes_and_bounds():
    report = run_evaluation(n_scenarios=12, seed=5)
    assert report.n_scenarios == 12
    assert len(report.results) == 12
    for rate in (report.baseline_deal_rate, report.reqmorph_deal_rate, report.deal_recovery_rate):
        assert 0.0 <= rate <= 1.0


def test_reqmorph_never_does_worse_than_baseline_per_scenario():
    report = run_evaluation(n_scenarios=15, seed=2)
    for r in report.results:
        if r.baseline.deal_reached:
            assert r.reqmorph.deal_reached


def test_reqmorph_deal_rate_at_least_baseline():
    report = run_evaluation(n_scenarios=20, seed=9)
    assert report.reqmorph_deal_rate >= report.baseline_deal_rate
