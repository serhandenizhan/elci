"""Seçmeli arşiv çıkarımı ve deneme hattı testleri. Ağ, Drive ve model gerekmez."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from src.extraction import pilot
from src.extraction.batch import read_manifest
from src.extraction.bosphorus_manifest import Row

ROOT = Path(__file__).resolve().parents[1]


def row(class_id, user, repeat="001", label="Ağrı"):
    return Row(class_id, f"User_{user}", repeat, label)


def make_tar(names: list[str]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in names:
            data = name.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class Flaky:
    """offset'ten okuyan sahte indirme; her bağlantı en çok `limit` bayt verir."""

    def __init__(self, data, limit, fail=False):
        self.data, self.limit, self.fail = data, limit, fail
        self.offsets: list[int] = []

    def __call__(self, offset):
        self.offsets.append(offset)
        chunk = io.BytesIO(self.data[offset : offset + self.limit])
        fail = self.fail

        class Response:
            def read(self, n):
                out = chunk.read(n)
                if not out and fail:
                    raise ConnectionError("reset")
                return out

            def close(self):
                pass

        return Response()


@pytest.mark.parametrize("fail", [False, True])
def test_stream_resumes_where_the_connection_dropped(fail):
    data = bytes(range(256)) * 4
    opener = Flaky(data, limit=100, fail=fail)
    stream = pilot.ResumableStream(opener, len(data), sleep=lambda s: None)
    got = b"".join(iter(lambda: stream.read(64), b""))
    assert got == data
    assert opener.offsets[:3] == [0, 100, 200]


def test_stream_gives_up_when_nothing_arrives():
    stream = pilot.ResumableStream(Flaky(b"", limit=1), total=10, sleep=lambda s: None)
    with pytest.raises(pilot.PilotError, match="0 of 10"):
        stream.read(4)


def test_extracts_only_wanted_videos_under_safe_names(tmp_path):
    data = make_tar([
        "set/User_2/0001_001.mp4",
        "set/User_2/0002_001.mp4",   # istenmeyen sınıf
        "../../User_4/0001_001.mp4",  # arşivdeki yol kullanılmaz
        "set/readme.txt",
    ])
    wanted = [row("0001", 2), row("0001", 4), row("0001", 5)]
    result = pilot.extract_selected(io.BytesIO(data), wanted, {"0001", "0002"}, tmp_path / "v")
    assert sorted(p.name for p in (tmp_path / "v").iterdir()) == ["0001_User_2_001.mp4", "0001_User_4_001.mp4"]
    assert set(result.files) == {"0001_User_2_001", "0001_User_4_001"}
    assert result.missing == ["0001_User_5_001"]


def test_hidden_files_in_the_archive_are_not_taken_as_videos(tmp_path):
    # macOS "._" dosyaları gerçek videodan önce gelebilir
    data = make_tar(["set/User_2/._0001_001.mp4", "set/User_2/0001_001.mp4"])
    result = pilot.extract_selected(io.BytesIO(data), [row("0001", 2)], {"0001"}, tmp_path)
    assert result.files["0001_User_2_001"].read_bytes() == b"set/User_2/0001_001.mp4"


def test_unreadable_layout_stops_early_with_examples(tmp_path):
    data = make_tar([f"set/clip{i}.mp4" for i in range(10)])
    with pytest.raises(pilot.PilotError, match="clip0"):
        pilot.extract_selected(io.BytesIO(data), [row("0001", 2)], {"0001"}, tmp_path, probe=5)


def test_model_specs_come_from_the_browser_file():
    specs = pilot.read_model_specs(ROOT / "web" / "js" / "models.js")
    assert set(specs) == {"hand", "pose"}
    assert specs["hand"].url.endswith("/hand_landmarker/float16/1/hand_landmarker.task")
    assert specs["hand"].url.startswith("https://storage.googleapis.com/")
    assert specs["pose"].sha256.startswith("59929e1d")


def test_model_with_wrong_hash_is_rejected(tmp_path):
    good = b"model"
    spec = pilot.ModelSpec("https://x/m.task", hashlib.sha256(good).hexdigest())
    assert pilot.fetch_model(spec, tmp_path, lambda url: good).read_bytes() == good
    bad = pilot.ModelSpec("https://x/n.task", spec.sha256)
    with pytest.raises(pilot.PilotError, match="SHA-256"):
        pilot.fetch_model(bad, tmp_path, lambda url: b"other")
    assert not (tmp_path / "n.task").exists()


class FakeExtractor:
    def extract_video(self, path):
        return [{"ts": 0, "pose": None, "left_hand": [[0.5, 0.5, 0.0]] * 21, "right_hand": None}]


def test_pilot_writes_npz_manifest_and_report_and_resumes(tmp_path):
    names = ["set/User_2/0001_001.mp4", "set/User_4/0001_001.mp4"]
    rows = [row("0001", 2), row("0001", 4)]
    out = tmp_path / "drive"
    opened = []

    def open_archive():
        opened.append(1)
        return io.BytesIO(make_tar(names))

    def run():
        return pilot.run_pilot(rows, {"0001"}, open_archive, FakeExtractor(), tmp_path / "videos", out)

    report = run()
    assert report["batch"]["succeeded"] == 2 and report["missing"] == []
    assert report["batch"]["hand_detection_rate"] == 1.0
    assert report["video_bytes"] > 0 and report["npz_bytes"] > 0 and report["seconds"]["total"] >= 0
    assert [s.label for s in read_manifest(out / "manifest.csv")] == ["Ağrı", "Ağrı"]
    assert json.loads((out / "pilot_report.json").read_text(encoding="utf-8"))["samples"] == 2
    # İkinci çalıştırma arşivi hiç açmaz.
    again = run()
    assert len(opened) == 1 and again["already_done"] == 2
    assert len(read_manifest(out / "manifest.csv")) == 2


class FakeHttp:
    def __init__(self, status, text=""):
        self.status_code, self.text = status, text
        self.raw = io.BytesIO(b"abc")

    def close(self):
        pass


def test_drive_opener_sends_token_and_range():
    seen = {}

    def get(url, headers, **kwargs):
        seen.update(url=url, **headers)
        return FakeHttp(206)

    pilot.drive_opener("FILE", lambda: "tok", get)(7)
    assert seen["url"].endswith("/files/FILE?alt=media")
    assert seen["Authorization"] == "Bearer tok" and seen["Range"] == "bytes=7-"


@pytest.mark.parametrize("status, offset", [(403, 0), (404, 0), (200, 5)])
def test_drive_opener_stops_on_permanent_errors(status, offset):
    with pytest.raises(pilot.PilotError, match=str(status)):
        pilot.drive_opener("F", lambda: "t", lambda url, **kw: FakeHttp(status, "quota"))(offset)


def test_drive_opener_leaves_server_errors_to_the_retry_loop():
    with pytest.raises(OSError, match="503"):
        pilot.drive_opener("F", lambda: "t", lambda url, **kw: FakeHttp(503))(0)


def test_notebook_is_clean_and_compiles():
    path = ROOT / "notebooks" / "bosphorus_pilot_extraction.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert code
    for cell in code:
        # Çıktılar veri seti yolları içerebilir; depoya çıktısız girer.
        assert cell["outputs"] == [] and cell["execution_count"] is None
        lines = "".join(cell["source"]).splitlines()
        compile("\n".join(l for l in lines if not l.lstrip().startswith(("!", "%"))), "cell", "exec")
    # Veri setinin paylaşım kimliği depoda tutulmaz.
    assert 'DATASET_FOLDER_ID = ""' in path.read_text(encoding="utf-8").replace('\\"', '"')


def test_videos_already_on_disk_are_not_streamed_again(tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "0001_User_2_001.mp4").write_bytes(b"x")
    (videos / "0001_User_4_001.mp4.part").write_bytes(b"half")  # yarım kalmış yazım

    def open_archive():
        return io.BytesIO(make_tar(["set/User_4/0001_001.mp4"]))

    rows = [row("0001", 2), row("0001", 4)]
    report = pilot.run_pilot(rows, {"0001"}, open_archive, FakeExtractor(), videos, tmp_path / "out")
    assert report["batch"]["succeeded"] == 2 and report["missing"] == []
    assert not list(videos.glob("*.part"))
