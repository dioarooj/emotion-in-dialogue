"""Scoring of the n8n triage replay, and the rules run through Node like in n8n."""
import shutil

import pytest

from automation.replay import rules_in_node, score


def test_score_counts():
    gold = ["anger", "sadness", "neutral", "joy", "fear", "neutral"]
    routes = ["escalate", "review", "escalate", "positive", "standard", "standard"]
    s = score(gold, routes)
    assert s["gold_negative"] == 3
    assert s["escalate_precision"] == 0.5
    assert s["escalate_recall"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["negative_reaching_a_person"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["share_of_traffic_to_people"] == 0.5
    assert s["non_negative_sent_to_people"] == 1
    assert s["positive_route_precision_joy"] == 1.0
    assert s["by_route"]["standard"]["messages"] == 2


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_rules_in_node():
    p = {"label": "anger", "confidence": 0.8, "probabilities": {"anger": 0.8, "neutral": 0.2}}
    q = {"label": "neutral", "confidence": 0.95, "probabilities": {"neutral": 0.95, "joy": 0.05}}
    assert [r["route"] for r in rules_in_node([p, q])] == ["escalate", "standard"]
