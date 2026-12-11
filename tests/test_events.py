import numpy as np

from sentinel.config import Settings
from sentinel.detectors import PersonObs
from sentinel.events import EventEngine
from sentinel.geometry import parse_zone


def person(track_id, box, lying=False):
    k, c = np.zeros((17, 2)), np.zeros(17)
    x1, y1, x2, y2 = box
    if lying:
        k[5] = k[6] = (x1 + 5, (y1 + y2) / 2)
        k[11] = k[12] = (x2 - 5, (y1 + y2) / 2 + 2)
    else:
        k[5] = k[6] = ((x1 + x2) / 2, y1 + 10)
        k[11] = k[12] = ((x1 + x2) / 2, y1 + 50)
    c[[5, 6, 11, 12]] = 1.0
    return PersonObs(track_id, box, k, c)


def count(engine, kind):
    return sum(e.type == kind for e in engine.events)


def test_fall_is_reported_once():
    engine = EventEngine(Settings(), fps=10, width=640, height=480)
    for f in range(10):
        engine.update(f, [person(1, (100, 100, 140, 220))], [])
    for f in range(10, 30):
        engine.update(f, [person(1, (80, 190, 200, 230), lying=True)], [])
    assert count(engine, "fall") == 1


def test_lying_from_the_start_is_not_a_fall():
    engine = EventEngine(Settings(), fps=10, width=640, height=480)
    for f in range(30):
        engine.update(f, [person(2, (80, 190, 200, 230), lying=True)], [])
    assert count(engine, "fall") == 0


def test_zone_intrusion_and_loitering():
    settings = Settings(zone=parse_zone("0.5,0;1,0;1,1;0.5,1"), loiter_seconds=2)
    engine = EventEngine(settings, fps=10, width=640, height=480)
    for f in range(5):
        engine.update(f, [person(3, (100, 100, 140, 220))], [])
    for f in range(5, 40):
        engine.update(f, [person(3, (400, 100, 440, 220))], [])
    assert count(engine, "zone_intrusion") == 1
    assert count(engine, "loitering") == 1


def test_hazard_alerts_respect_cooldown():
    engine = EventEngine(Settings(alert_cooldown=5), fps=10, width=640, height=480)
    for f in range(30):
        engine.update(f, [], [("fire", 0.9, (0, 0, 10, 10))])
    assert count(engine, "fire") == 1
