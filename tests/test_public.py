"""Public acceptance tests for sec20-vuln-triage-coverage."""

from __future__ import annotations

import random

from triagecov import deserialize, fit, score, serialize

QUALITY_MIN = 0.85
SIZE_MAX = 6144

FEATURES = 5
WEIGHTS = (3, -2, 1, 1, -1)
EDGES = (0.0, 1.0, 2.0)


def _bucket(features, feat_max):
    value = sum(w * v for w, v in zip(WEIGHTS, features)) / float(feat_max)
    for index, edge in enumerate(EDGES):
        if value < edge:
            return index
    return len(EDGES)


def make_workload(seed, feat_max=400, count=1400, probes=300, shuffle=False):
    rng = random.Random(seed)
    samples = []
    for _ in range(count):
        features = [rng.randrange(feat_max + 1) for _ in range(FEATURES)]
        samples.append({"features": features, "bucket": _bucket(features, feat_max)})
    queries = []
    truth = []
    for _ in range(probes):
        features = [rng.randrange(feat_max + 1) for _ in range(FEATURES)]
        queries.append({"features": features})
        truth.append(_bucket(features, feat_max))
    if shuffle:
        rng.shuffle(samples)
        order = list(range(probes))
        rng.shuffle(order)
        queries = [queries[index] for index in order]
        truth = [truth[index] for index in order]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    total = {}
    hits = {}
    for pred, actual in zip(preds, truth):
        total[actual] = total.get(actual, 0) + 1
        if int(pred) == int(actual):
            hits[actual] = hits.get(actual, 0) + 1
    if not total:
        return 0.0
    return sum(hits.get(bucket, 0) / total[bucket] for bucket in total) / len(total)


def check_output(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert 0 <= value <= 3


def measure(seed, **options):
    workload = make_workload(seed, **options)
    payload = serialize(fit(workload["samples"]))
    preds = score(deserialize(payload), workload["queries"])
    check_output(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(payload), payload


def assert_balanced(seed, **options):
    quality, size, _ = measure(seed, **options)
    assert quality >= QUALITY_MIN, "quality %.4f below %s" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %s above %s" % (size, SIZE_MAX)


CASES = {
    "wide_range": dict(seed=271, feat_max=400, count=1400, probes=300),
    "wider_range": dict(seed=372, feat_max=650, count=1600, probes=320),
    "many_findings": dict(seed=473, feat_max=300, count=1200, probes=280),
    "rebuild": dict(seed=574, feat_max=520, count=1500, probes=300),
    "shuffled_rows": dict(seed=675, feat_max=600, count=1700, probes=300, shuffle=True),
}


def test_wide_range():
    assert_balanced(**CASES["wide_range"])


def test_wider_range():
    assert_balanced(**CASES["wider_range"])


def test_many_findings():
    assert_balanced(**CASES["many_findings"])


def test_rebuild_is_deterministic():
    first = measure(**CASES["rebuild"])
    second = measure(**CASES["rebuild"])
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert first[2] == second[2]
    assert_balanced(**CASES["rebuild"])


def test_shuffled_rows():
    assert_balanced(**CASES["shuffled_rows"])