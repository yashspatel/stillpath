import json
import os
import subprocess
import time

import pytest
from fastapi.testclient import TestClient

from video_stabilizer import media
from video_stabilizer.server import _claim, _remove_abandoned, create_app

HEAD = {"X-Video-Stabilizer": "1"}


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", headers=HEAD) as c:
        c.folder = tmp_path
        yield c


def add(client, file, name=None):
    r = client.post("/api/videos", params={"name": name or file.name}, content=file.read_bytes())
    assert r.status_code == 200, r.text
    return f"/api/videos/{r.json()['id']}", r.json()


def wait(client, url, states=("done", "error", "cancelled")):
    seen = []
    for _ in range(600):
        s = client.get(url).json()
        seen.append(s)
        if s["status"] in states:
            return s, seen
        time.sleep(0.02)
    raise AssertionError("timed out")


def run(client, url, **settings):
    assert client.post(f"{url}/stabilize", json=settings).status_code == 202
    end, seen = wait(client, url)
    assert end["status"] == "done", end
    return client.get(f"{url}/result").json(), seen


def test_whole_visit(client, shaky_clip):
    url, facts = add(client, shaky_clip, "Mein Urlaub é.mp4")
    assert (facts["width"], facts["height"], facts["fps"]) == (640, 360, 30)
    r, seen = run(client, url)
    assert r["name"] == "Mein Urlaub é_stabilized.mp4"
    assert r["frames"] == 90 and r["shake"][1] < 0.2 * r["shake"][0]
    assert len(r["chart"]["seconds"]) == len(r["chart"]["x"][0]) == len(r["chart"]["y"][1]) == 90
    progress = [s["progress"] for s in seen if s.get("progress") is not None]
    assert progress == sorted(progress) and progress[-1] <= 1

    # Playing: browsers ask for parts of the file.
    part = client.get(f"{url}/result/video", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100
    full = client.get(f"{url}/result/video", params={"download": True})
    assert "attachment" in full.headers["content-disposition"]
    saved = client.folder / "check.mp4"
    saved.write_bytes(full.content)
    assert media.probe(saved).has_audio

    assert client.post(f"{url}/measure").status_code == 202
    wait(client, url)
    m = client.get(f"{url}/result").json()["measured"]
    assert m["shake_removed_percent"] > 80

    assert client.delete(url).status_code == 200
    assert client.get(url).status_code == 404
    assert [p.name for p in client.folder.iterdir()] == ["check.mp4"]


def test_new_strength_reuses_the_motion_data(client, shaky_clip):
    url, _ = add(client, shaky_clip)
    first, _ = run(client, url, strength=20)
    second, seen = run(client, url, strength=90)
    assert not any(s.get("stage") == "Analysing" for s in seen)
    assert second["shake"][1] < first["shake"][1]
    assert second["run"] == 2
    # The older result is gone; another mode needs a new analysis and still works.
    assert len(list(client.folder.glob("*/result*"))) == 1
    assert run(client, url, mode="quality")[0]["readout"] is not None


def test_cancel_keeps_the_previous_result(client, shaky_clip, monkeypatch):
    url, _ = add(client, shaky_clip)
    run(client, url)
    from video_stabilizer import warp
    real = warp.Warper.__call__
    monkeypatch.setattr(warp.Warper, "__call__",
                        lambda *a: (time.sleep(0.05), real(*a))[1])
    client.post(f"{url}/stabilize", json={"strength": 80})
    assert client.post(f"{url}/stabilize", json={}).status_code == 409
    wait(client, url, ("running",))
    client.post(f"{url}/cancel")
    assert wait(client, url)[0]["status"] == "cancelled"
    assert client.get(f"{url}/result/video").status_code == 200
    assert not list(client.folder.glob("*/*partial*"))


def test_formats_the_browser_cannot_play_get_a_preview(client, shaky_clip, tmp_path_factory):
    avi = tmp_path_factory.mktemp("avi") / "old camera.avi"
    subprocess.run([media.ffmpeg_exe(), "-v", "error", "-i", str(shaky_clip), "-c:v", "mpeg4",
                    "-c:a", "libmp3lame", "-t", "1", str(avi)], check=True)
    url, _ = add(client, avi)
    r, _ = run(client, url, mode="fast", gpu=False)
    assert r["name"].endswith(".avi")
    for which in ("original", "result"):
        got = client.get(f"{url}/{which}/preview")
        assert got.status_code == 200 and got.content[4:8] == b"ftyp"


def test_bad_input_is_refused(client, shaky_clip):
    r = client.post("/api/videos", params={"name": "notes.txt"}, content=b"hello")
    assert r.status_code == 415 and "could not be read" in r.json()["detail"]
    assert not list(client.folder.iterdir())
    url, _ = add(client, shaky_clip)
    assert client.post(f"{url}/stabilize", json={"strength": 900}).status_code == 422
    assert client.get(f"{url}/result").status_code == 404
    odd, facts = add(client, shaky_clip, r"..\..\evil/../x.mp4")
    assert facts["name"] == "x.mp4"


def test_other_websites_are_locked_out(client):
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 403
    bare = TestClient(client.app, base_url="http://127.0.0.1")
    assert bare.post("/api/videos", params={"name": "a.mp4"}, content=b"x").status_code == 403
    assert bare.get("/").status_code == 200
    assert "frame-ancestors 'none'" in bare.get("/").headers["content-security-policy"]


def test_videos_left_by_a_killed_server_are_removed(tmp_path):
    def folder(name):
        f = tmp_path / name
        f.mkdir()
        (f / "source.mp4").write_bytes(b"x")
        return f
    running, dead, reused, strange = map(folder, (
        "video-stabilizer-a", "video-stabilizer-b", "video-stabilizer-c", "video-stabilizer-d"))
    _claim(running)
    (dead / "owner.json").write_text(json.dumps([2 ** 30, 0]))
    (reused / "owner.json").write_text(json.dumps([os.getpid(), 1.0]))  # number used again
    _remove_abandoned(tmp_path)
    assert sorted(p.name[-1] for p in tmp_path.iterdir()) == ["a", "d"]


def test_browser_tab_has_an_icon(client):
    page = client.get("/").text
    for file, kind in (("favicon.ico", "icon"), ("icon.svg", "svg"), ("apple-touch-icon.png", "png")):
        assert f'href="{file}"' in page
        r = client.get(f"/{file}")
        assert r.status_code == 200 and kind in r.headers["content-type"]
