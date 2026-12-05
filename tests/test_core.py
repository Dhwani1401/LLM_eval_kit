from evalkit.calibrate import cohens_kappa, calibrate
from evalkit.compare import compare_runs
from evalkit.config import load_suite, render
from evalkit.models import Assertion
from evalkit.providers import Completion
from evalkit.runner import percentile, run_suite
from evalkit.scorers import aggregate, parse_judge_reply, score


def A(type, value=None, **options):
    return Assertion(type=type, value=value, options=options)


def test_render_and_missing_var():
    assert render("hi {{ name }}", {"name": "Dhwani"}) == "hi Dhwani"
    try:
        render("hi {{x}}", {})
        assert False, "should raise"
    except KeyError:
        pass


def test_basic_scorers():
    out = '```json\n{"a": {"b": 3}}\n```'
    results = score(out, [A("json_valid"), A("json_field", 3, field="a.b"), A("contains", "JSON".lower()),
                          A("regex", r"\"b\""), A("not_contains", "zzz"), A("max_chars", 100)], {})
    assert all(r.passed for r in results), [r.reason for r in results if not r.passed]
    assert not score("nope", [A("exact", "yes")], {})[0].passed


def test_aggregate_weights():
    rs = score("abc", [A("contains", "abc"), A("contains", "zzz")], {})
    passed, sc = aggregate(rs)
    assert passed is False and sc == 0.5


def test_unknown_assertion_raises():
    try:
        score("x", [A("bogus")], {})
        assert False
    except ValueError as e:
        assert "bogus" in str(e)


def test_judge_parsing():
    assert parse_judge_reply('{"verdict": "pass", "reason": "ok"}') == (True, "ok")
    assert parse_judge_reply('Sure! {"verdict": "FAIL", "reason": "bad"} thanks')[0] is False
    assert parse_judge_reply("gibberish")[0] is False


def test_kappa():
    assert cohens_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert abs(cohens_kappa([True, True, False, False], [True, False, True, False])) < 1e-9  # chance level
    assert cohens_kappa([], []) == 0.0


class FakeJudge:
    def complete(self, prompt, system=None, max_tokens=1024, temperature=0.0):
        verdict = "pass" if "4" in prompt.split("RESPONSE:")[1].split("RUBRIC:")[0] else "fail"
        return Completion(text='{"verdict": "%s", "reason": "r"}' % verdict)


def test_calibrate_with_fake_judge():
    ex = [{"id": 1, "input": "2+2", "output": "4", "human": "pass"},
          {"id": 2, "input": "2+2", "output": "5", "human": "fail"},
          {"id": 3, "input": "2+2", "output": "four", "human": "pass"}]
    cal = calibrate(ex, FakeJudge(), "be right")
    assert cal.n == 3 and cal.confusion["fn"] == 1 and abs(cal.agreement - 2 / 3) < 1e-9


def test_run_suite_end_to_end_and_compare():
    suite = load_suite("examples/suite.yaml")
    run = run_suite(suite, workers=2)
    assert len(run["results"]) == 4
    by = {(s["model"]): s for s in run["summary"]}
    assert by["mock:echo"]["pass_rate"] == 0.5   # echo passes 'mentions-topic' only; 'suggests-fix' needs a real answer
    assert by["mock:refuse"]["pass_rate"] == 0.0
    assert by["mock:echo"]["cost_usd"] > 0

    same = compare_runs(run, run)
    assert not same.failed and not same.regressions

    worse = {**run, "summary": [{**s, "pass_rate": s["pass_rate"] - 0.25} for s in run["summary"]],
             "results": [{**r, "passed": False} for r in run["results"]]}
    c = compare_runs(run, worse, max_drop=0.1)
    assert c.failed and len(c.regressions) == 1
    assert not compare_runs(run, worse, max_drop=0.5).failed


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == 3 and percentile([], 95) == 0.0
