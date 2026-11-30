from pathlib import Path

import numpy as np
import pytest

from core.config import CameraConfig
from core.types import BBox, Frame, Track
from core.vision.reid.linker import CrossCameraReId, IdentityLinker, ReIdConfigRuntime, build_reid_model

ROOT = Path(__file__).parents[1]
OSNET = ROOT / "models" / "osnet_x1_0.onnx"
VIDEO = ROOT.parent / "test-media" / "people-detection.mp4"
DIM = 16
IMG = np.zeros((480, 640, 3), np.uint8)
P1, P2, P3, P4 = "p_000001", "p_000002", "p_000003", "p_000004"


def person(i):
    return np.eye(DIM)[i]


def looks_like_person0(cos):
    return cos * person(0) + np.sqrt(1 - cos * cos) * person(DIM - 1)


class FakeEmbedder:
    """Each box shows a known appearance vector; adds small deterministic noise."""

    def __init__(self):
        self.who: dict[BBox, np.ndarray] = {}
        self.calls: list[BBox] = []
        self._rng = np.random.default_rng(0)

    def embed(self, frame, boxes):
        self.calls += boxes
        out = np.array([self.who[b] + self._rng.normal(0, 0.005, DIM) for b in boxes])
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class World:
    def __init__(self, cameras=None, **settings):
        self.emb = FakeEmbedder()
        cfg = ReIdConfigRuntime("", (128, 256), 0.7, **settings)
        self.linker = IdentityLinker(self.emb, cfg, {0}, cameras)
        self.reid = CrossCameraReId(self.linker)

    def step(self, cam, ts, people):
        """people: {track_id: vector or (vector, box)} -> {track_id: global id} for linked tracks."""
        tracks = []
        for slot, (tid, p) in enumerate(people.items()):
            vec, box = p if isinstance(p, tuple) else (p, BBox(10 + 80 * slot, 100, 70 + 80 * slot, 260))
            self.emb.who[box] = vec
            tracks.append(Track(cam, tid, 0, box, 0.9, ts))
        return {l.track_id: l.global_person_id for l in self.reid.link(Frame(cam, 0, ts, IMG), tracks)}


def cam(cid, *neighbors):
    return CameraConfig(id=cid, rtsp_url="", enabled=True, neighbor_cameras=list(neighbors), shelves=[], exits=[])


def test_track_keeps_its_id_and_is_embedded_once_per_refresh():
    w = World()
    for ts in range(0, 5000, 100):
        assert w.step("cam", ts, {1: person(1), 2: person(2)}) == {1: P1, 2: P2}
    # per track: the deciding crop at 0 s, then one refresh at 1, 2, 3 and 4 s
    assert len(w.emb.calls) == 2 * 5


def test_tracker_id_swap_does_not_cross_the_identities():
    w = World()
    x, y = person(1), person(2)
    assert w.step("cam", 0, {1: x, 2: y}) == {1: P1, 2: P2}
    before = len(w.emb.calls)
    for ts in range(100, 4100, 100):
        # the tracker swapped the two people: ids stay sticky, but the wrong crops must not enter the banks
        assert w.step("cam", ts, {1: y, 2: x}) == {1: P1, 2: P2}
    # rejected refreshes are still rate-limited: one attempt per second per track (1, 2, 3, 4 s), not one per frame
    assert len(w.emb.calls) - before == 2 * 4
    # both tracks end; each person later comes back alone on a new track
    assert w.step("cam", 6000, {3: x}) == {3: P1}
    assert w.step("cam", 8000, {4: y}) == {4: P2}


def test_new_track_of_a_lost_person_gets_the_old_id():
    w = World()
    a, b = person(1), person(2)
    assert w.step("cam", 0, {1: a, 2: b}) == {1: P1, 2: P2}
    assert w.step("cam", 100, {1: a, 2: b}) == {1: P1, 2: P2}
    # track 1 is lost behind a shelf; the tracker starts track 7 for the same person 2 s later
    assert w.step("cam", 2100, {2: b, 7: a}) == {2: P2, 7: P1}


def test_camera_layout_limits_matches():
    w = World(cameras=[cam("a", "b"), cam("b", "a"), cam("c", "b"), cam("d")])
    a, b, c = person(1), person(2), person(3)
    assert w.step("a", 0, {1: a, 2: b}) == {1: P1, 2: P2}
    assert w.step("b", 1000, {3: a}) == {3: P1}  # b is a neighbour of a
    assert w.step("c", 1000, {4: b}) == {4: P3}  # last seen on a, and c is not a neighbour of a
    assert w.step("d", 1000, {5: c}) == {5: P4}
    assert w.step("a", 2000, {6: c}) == {6: P4}  # d has no neighbours configured: anywhere goes


def test_different_people_get_different_ids_and_new_tracks_are_assigned_jointly():
    # X and Y look alike (cosine 0.6, as different shoppers do with OSNet) but are different people.
    x = person(0)
    y = 0.6 * person(0) + 0.8 * person(1)
    # Track 3 is Y, track 4 is X. Greedy gives track 3 its closest identity X (0.90) and leaves
    # track 4 with Y (0.50) -> a new id. Jointly: 3 -> Y (0.85), 4 -> X (0.88).
    t3 = 0.9 * person(0) + 0.3875 * person(1) + np.sqrt(0.03984375) * person(2)
    t4 = 0.88 * person(0) - 0.035 * person(1) + np.sqrt(0.224375) * person(3)
    w = World()
    assert w.step("cam", 0, {1: x}) == {1: P1}
    assert w.step("cam", 1000, {2: y}) == {2: P2}
    assert w.step("cam", 2000, {3: t3, 4: t4}) == {3: P2, 4: P1}


def test_identity_visible_on_a_camera_is_not_given_to_a_second_track_there():
    w = World()
    assert w.step("cam", 0, {1: person(1)}) == {1: P1}
    assert w.step("cam", 100, {1: person(1), 2: person(1)}) == {1: P1, 2: P2}


@pytest.mark.parametrize("cos, expected", [(0.72, P1), (0.68, P2)])
def test_borderline_similarity_waits_for_more_crops(cos, expected):
    w = World()  # threshold 0.7, margin 0.05, max_crops 5
    assert w.step("cam", 0, {1: person(0)}) == {1: P1}
    for i in range(4):
        assert w.step("cam", 1000 + 100 * i, {2: looks_like_person0(cos)}) == {}
    assert w.step("cam", 1400, {2: looks_like_person0(cos)}) == {2: expected}


def test_bad_crops_are_never_embedded():
    w = World()
    tiny = BBox(10, 10, 30, 50)  # 40 px tall
    wide = BBox(100, 300, 300, 380)  # height / width = 0.4
    front, behind = BBox(350, 100, 410, 260), BBox(360, 100, 420, 260)
    good = BBox(500, 100, 560, 260)
    people = {1: (person(1), tiny), 2: (person(2), wide), 3: (person(3), front), 4: (person(4), behind), 5: (person(5), good)}
    assert w.step("cam", 0, people) == {5: P1}
    assert w.emb.calls == [good]
    # a bound track stays linked through bad crops, which do not refresh its identity
    covering = BBox(510, 100, 570, 260)
    assert w.step("cam", 1500, {5: (person(5), good), 6: (person(6), covering)}) == {5: P1}
    assert w.emb.calls == [good]


def test_identity_is_forgotten_after_ttl_and_ids_are_deterministic():
    def run():
        w = World(gallery_ttl_s=10)
        a, b = person(1), person(2)
        return [w.step("cam", 0, {1: a}), w.step("cam", 5000, {2: a, 3: b}), w.step("cam", 16000, {4: a})]

    assert run() == [{1: P1}, {2: P1, 3: P2}, {4: P3}] == run()


def test_binding_of_an_ended_track_is_dropped_but_the_identity_is_kept():
    w = World()  # binding_keep_s 10, gallery_ttl_s 600
    assert w.step("cam", 0, {1: person(1)}) == {1: P1}
    w.step("cam", 10500, {2: person(2)})  # track 1 has been gone for 10.5 s
    assert ("cam", 1) not in w.linker._bound
    assert w.step("cam", 12000, {3: person(1)}) == {3: P1}


def test_no_model_configured_links_nothing():
    cfg = ReIdConfigRuntime(onnx_path="", input_size=(128, 256), similarity_threshold=0.7, gallery_ttl_s=60.0)
    reid = CrossCameraReId(build_reid_model(cfg, person_class_ids={0}))
    assert reid.link(Frame("cam", 0, 0, IMG), [Track("cam", 1, 0, BBox(0, 0, 60, 160), 0.9, 0)]) == []


def test_osnet_on_real_footage():
    if not OSNET.exists() or not VIDEO.exists():
        pytest.skip("needs models/osnet_x1_0.onnx and test-media/people-detection.mp4")
    import cv2

    from core.vision.reid.osnet import OsNetEmbedder

    cap, frames = cv2.VideoCapture(str(VIDEO)), {}
    for i in range(367):
        ok, img = cap.read()
        assert ok
        if i in (30, 360, 366):
            frames[i] = img
    cap.release()
    # Boxes from RT-DETR, checked by eye: man in the plaid shirt at frames 360 and 366 (0.5 s apart),
    # man in the hat at 360, woman in the dark top at 30.
    man_360, hat_360, man_366, woman_30 = BBox(195, 94, 316, 383), BBox(444, 167, 586, 431), BBox(198, 66, 312, 313), BBox(288, 141, 395, 400)
    emb = OsNetEmbedder(str(OSNET))
    e360 = emb.embed(Frame("c", 360, 0, frames[360]), [man_360, hat_360])
    e366 = emb.embed(Frame("c", 366, 0, frames[366]), [man_366])
    e30 = emb.embed(Frame("c", 30, 0, frames[30]), [woman_30])
    assert e360.shape == (2, 512) and np.allclose(np.linalg.norm(e360, axis=1), 1, atol=1e-5)
    assert emb.embed(Frame("c", 360, 0, frames[360]), []).shape == (0, 512)
    same = float(e360[0] @ e366[0])
    different = max(float(e360[0] @ e360[1]), float(e360[0] @ e30[0]), float(e366[0] @ e30[0]))
    assert same > different

    # the whole path the API builds
    cfg = ReIdConfigRuntime(onnx_path=str(OSNET), input_size=(128, 256), similarity_threshold=0.7, gallery_ttl_s=60.0)
    reid = CrossCameraReId(build_reid_model(cfg, person_class_ids={0}))
    tracks = [Track("c", 1, 0, man_360, 0.9, 0), Track("c", 2, 0, hat_360, 0.9, 0)]
    assert [l.global_person_id for l in reid.link(Frame("c", 360, 0, frames[360]), tracks)] == [P1, P2]
