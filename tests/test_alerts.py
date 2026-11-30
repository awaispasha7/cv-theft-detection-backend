from core.alerts.manager import AlertManager, AlertsConfig
from core.types import Event


def ev(ts=0, cam="c1", subj="p1", sev="medium", type_="theft"):
    return Event(type_, ts, cam, subj, {"severity": sev} if sev else {})


def test_non_alert_event_ignored():
    assert AlertManager().offer(ev(sev=None)) is None


def test_first_alert_and_merge():
    m = AlertManager(AlertsConfig(cooldown_s=10))
    a = m.offer(ev(0))
    assert a.alert_id == "a_000001" and a.count == 1 and a.payload["cameras"] == ["c1"]
    assert m.offer(ev(5000)) is None
    assert m.offer(ev(12000, cam="c2")) is None  # within 10 s of last_ts (5000); other camera
    assert (a.count, a.last_ts_ms, a.payload["cameras"]) == (3, 12000, ["c1", "c2"])


def test_severity_raise_returns_same_alert():
    m = AlertManager()
    a = m.offer(ev(0, sev="medium"))
    assert m.offer(ev(1, sev="medium")) is None
    assert m.offer(ev(2, sev="low")) is None
    b = m.offer(ev(3, sev="high"))
    assert b is a and a.severity == "high" and a.count == 3  # the low event is below min_severity: not counted


def test_after_cooldown_new_alert():
    m = AlertManager(AlertsConfig(cooldown_s=10))
    m.offer(ev(0))
    b = m.offer(ev(10001))
    assert b.alert_id == "a_000002"


def test_keys_subject_type_camera():
    m = AlertManager()
    assert m.offer(ev(0, subj="p1")) and m.offer(ev(1, subj="p2")) and m.offer(ev(2, type_="other"))
    assert m.offer(ev(3, subj=None, cam="c1")) and m.offer(ev(4, subj=None, cam="c2"))
    assert m.offer(ev(5, subj=None, cam="c1")) is None


def test_recent_order_and_cap():
    m = AlertManager()
    for i in range(1100):
        m.offer(ev(i, subj=f"p{i}"))
    r = m.recent(3)
    assert [a.alert_id for a in r] == ["a_001098", "a_001099", "a_001100"]
    assert len(m.recent(5000)) == 1000


def test_min_severity():
    assert AlertManager().offer(ev(sev="low")) is None
    assert AlertManager().offer(ev(sev="weird")) is None
    assert AlertManager(AlertsConfig(min_severity="low")).offer(ev(sev="low")).severity == "low"
    assert AlertManager(AlertsConfig(min_severity="low")).offer(ev(sev="weird")).severity == "low"
    m = AlertManager()
    assert m.offer(ev(0, sev="low")) is None and m.recent() == []
    a = m.offer(ev(1, sev="medium"))
    assert m.offer(ev(2, sev="high")) is a and a.severity == "high"
