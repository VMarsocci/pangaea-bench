"""EOTDL download client against a local fake of the EOTDL API."""

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pangaea.datasets import eotdl

KEY = "good-key"
FILES = {  # same layout as Five-Billion-Pixels on EOTDL
    "README.md": b"# FBP",
    "cropped/new/train/images/a.tif": b"a" * 1000,
    "cropped/new/train/labels/a.tif": b"b" * 10,
    "other/train/images/c.tif": b"c" * 50,
}
SUB = "cropped/new"


class FakeEOTDL:
    def __init__(self, files, tmp_path):
        self.files = dict(files)
        self.requests = []  # paths of blob downloads
        self.corrupt = set()  # names served with wrong content
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self.handler())
        self.url = f"http://127.0.0.1:{self.server.server_port}/"
        rows = [{"id": n, "assets": {"asset": {
            "href": f"{self.url}datasets/ds1/stage/{n}", "size": len(b),
            "checksum": hashlib.sha1(b).hexdigest()}}} for n, b in self.files.items()]
        rows.append({"id": "README.md", "assets": {"asset": {
            "href": "https://example.org/README.md", "size": None, "checksum": None}}})
        cat = tmp_path / "catalog.parquet"
        pq.write_table(pa.Table.from_pylist(rows), cat)
        self.files["catalog.v1.parquet"] = cat.read_bytes()

    def handler(self):
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, code, body, ctype="application/json"):
                body = json.dumps(body).encode() if not isinstance(body, bytes) else body
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                u = urlparse(self.path)
                if u.path == "/datasets":
                    name = parse_qs(u.query)["name"][0]
                    if name != "Five-Billion-Pixels":
                        return self.send(404, {"detail": "not found"})
                    return self.send(200, {"id": "ds1", "name": name,
                                           "versions": [{"version_id": 1}]})
                if u.path.startswith("/datasets/ds1/stage/"):
                    if self.headers.get("X-API-Key") != KEY:
                        return self.send(401, {"detail": "Not authenticated"})
                    name = u.path.split("/stage/", 1)[1]
                    return self.send(200, {"presigned_url": f"{fake.url}blob/{name}"})
                if u.path.startswith("/blob/"):
                    name = u.path[len("/blob/"):]
                    fake.requests.append(name)
                    data = fake.files[name]
                    if name in fake.corrupt:
                        data = b"x" * len(data)
                    return self.send(200, data, "application/octet-stream")
                self.send(404, {"detail": "Not Found"})

        return H

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *a):
        self.server.shutdown()


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(eotdl.time, "sleep", lambda s: None)
    monkeypatch.setattr(eotdl, "CREDS_PATH", tmp_path / "no-creds.json")
    monkeypatch.setenv("EOTDL_API_KEY", KEY)
    with FakeEOTDL(FILES, tmp_path) as fake:
        monkeypatch.setenv("EOTDL_API_URL", fake.url)
        yield fake


def test_downloads_only_the_subdir(api, tmp_path):
    root = tmp_path / "data" / "FiveBillionPixels" / "cropped"
    eotdl.download_eotdl_dataset("Five-Billion-Pixels", root, subdir=SUB)
    assert (root / "train/images/a.tif").read_bytes() == FILES["cropped/new/train/images/a.tif"]
    assert (root / "train/labels/a.tif").read_bytes() == FILES["cropped/new/train/labels/a.tif"]
    assert not (root / "train/images/c.tif").exists()
    assert sorted(p.name for p in root.parent.iterdir()) == [".cropped.eotdl.lock", "cropped"]
    assert "other/train/images/c.tif" not in api.requests and "README.md" not in api.requests


def test_existing_target_is_not_downloaded_again(api, tmp_path):
    root = tmp_path / "cropped"
    eotdl.download_eotdl_dataset("Five-Billion-Pixels", root, subdir=SUB)
    n = len(api.requests)
    eotdl.download_eotdl_dataset("Five-Billion-Pixels", root, subdir=SUB)
    assert len(api.requests) == n


def test_interrupted_download_resumes_without_refetching_complete_files(api, tmp_path):
    root = tmp_path / "cropped"
    staging = tmp_path / ".cropped.eotdl-partial"
    done = staging / "train/images/a.tif"
    done.parent.mkdir(parents=True)
    done.write_bytes(FILES["cropped/new/train/images/a.tif"])
    (staging / "train/labels").mkdir(parents=True)
    (staging / "train/labels/a.tif.part").write_bytes(b"b")  # cut off mid-file
    eotdl.download_eotdl_dataset("Five-Billion-Pixels", root, subdir=SUB)
    assert "cropped/new/train/images/a.tif" not in api.requests
    assert (root / "train/labels/a.tif").read_bytes() == FILES["cropped/new/train/labels/a.tif"]
    assert not list(root.rglob("*.part")) and not staging.exists()


def test_checksum_mismatch_fails_and_leaves_no_target(api, tmp_path):
    api.corrupt.add("cropped/new/train/labels/a.tif")
    root = tmp_path / "cropped"
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        eotdl.download_eotdl_dataset("Five-Billion-Pixels", root, subdir=SUB, workers=1)
    assert not root.exists()
    assert api.requests.count("cropped/new/train/labels/a.tif") == eotdl.RETRIES


def test_missing_credentials_explain_how_to_get_them(api, tmp_path, monkeypatch):
    monkeypatch.delenv("EOTDL_API_KEY")
    with pytest.raises(eotdl.EOTDLAuthError, match="EOTDL_API_KEY"):
        eotdl.download_eotdl_dataset("Five-Billion-Pixels", tmp_path / "x")
    assert not api.requests


def test_wrong_key_is_an_auth_error(api, tmp_path, monkeypatch):
    monkeypatch.setenv("EOTDL_API_KEY", "bad")
    with pytest.raises(eotdl.EOTDLAuthError, match="401"):
        eotdl.download_eotdl_dataset("Five-Billion-Pixels", tmp_path / "x")


def test_credentials_from_eotdl_login(tmp_path, monkeypatch):
    monkeypatch.delenv("EOTDL_API_KEY", raising=False)
    creds = tmp_path / "creds.json"
    monkeypatch.setattr(eotdl, "CREDS_PATH", creds)
    creds.write_text(json.dumps({"id_token": "tok"}))
    assert eotdl.auth_headers() == {"Authorization": "Bearer tok"}
    creds.write_text(json.dumps({"api_key": "k"}))
    assert eotdl.auth_headers() == {"X-API-Key": "k"}


def test_unknown_dataset(api, tmp_path):
    with pytest.raises(FileNotFoundError, match="Nope"):
        eotdl.download_eotdl_dataset("Nope", tmp_path / "x")


def test_unknown_subdir(api, tmp_path):
    with pytest.raises(FileNotFoundError, match="no files under 'cropd'"):
        eotdl.download_eotdl_dataset("Five-Billion-Pixels", tmp_path / "x", subdir="cropd")


@pytest.mark.parametrize("name", ["/etc/passwd", "a/../../b", ""])
def test_unsafe_catalogue_names_are_rejected(name):
    with pytest.raises(ValueError):
        eotdl.safe_relpath(name)


def test_select_without_common_folder():
    files = [{"name": "cropped/a.tif"}, {"name": "dom_adapt/b.tif"}]
    assert [str(r) for _, r in eotdl.select(files, "dom_adapt")] == ["b.tif"]
    assert [str(r) for _, r in eotdl.select(files)] == ["cropped/a.tif", "dom_adapt/b.tif"]


def test_select_strips_a_folder_shared_by_all_files():
    files = [{"name": "FBP/cropped/a.tif"}, {"name": "FBP/dom_adapt/b.tif"}]
    assert [str(r) for _, r in eotdl.select(files, "cropped")] == ["a.tif"]


def test_parse_url():
    assert eotdl.parse_url("eotdl://Five-Billion-Pixels/cropped/new") == ("Five-Billion-Pixels", "cropped/new")
    assert eotdl.parse_url("eotdl://DynamicEarthNet") == ("DynamicEarthNet", "")
    with pytest.raises(ValueError):
        eotdl.parse_url("https://example.org")


def test_download_dataset_respects_auto_download(tmp_path):
    ds = SimpleNamespace(root_path=str(tmp_path / "x"), dataset_name="DynamicEarthNet",
                         download_url="eotdl://DynamicEarthNet", auto_download=False)
    with pytest.raises(FileNotFoundError, match="auto_download"):
        eotdl.download_dataset(ds)


def test_dataset_classes_use_the_eotdl_client(api, tmp_path):
    """FiveBillionPixels with a missing root_path downloads through EOTDL on construction."""
    from omegaconf import OmegaConf
    from hydra.utils import instantiate

    from tests.conftest import REPO

    cfg = OmegaConf.load(REPO / "configs/dataset/fivebillionpixels.yaml")
    cfg.root_path = str(tmp_path / "FiveBillionPixels" / "cropped")
    assert cfg.download_url == "eotdl://Five-Billion-Pixels/cropped/new" and cfg.auto_download
    ds = instantiate(cfg, split="train")
    assert len(ds) == 1 and (tmp_path / "FiveBillionPixels/cropped/train/images/a.tif").exists()


def test_pastis_downloads_pinned_hf_snapshot_of_what_the_loader_reads(tmp_path, monkeypatch):
    from pangaea.datasets import pastis

    calls = []
    monkeypatch.setattr(pastis, "snapshot_download", lambda **kw: calls.append(kw))
    ds = SimpleNamespace(root_path=str(tmp_path / "PASTIS-HD"), download_url="IGNF/PASTIS-HD",
                         auto_download=True)
    pastis.Pastis.download(ds)
    (kw,) = calls
    assert kw["repo_id"] == "IGNF/PASTIS-HD" and kw["revision"] == pastis._HF_REVISION
    assert {"DATA_S2/*", "DATA_S1A/*", "DATA_SPOT/*", "ANNOTATIONS/TARGET_*"} <= set(kw["allow_patterns"])
    with pytest.raises(FileNotFoundError, match="auto_download"):
        pastis.Pastis.download(SimpleNamespace(**{**vars(ds), "auto_download": False}))


def test_dataset_without_eotdl_url_explains_manual_download(tmp_path):
    ds = SimpleNamespace(root_path=str(tmp_path / "dom_adapt"), dataset_name="FiveBillionPixels",
                         download_url=None, auto_download=False)
    with pytest.raises(FileNotFoundError, match="cannot be downloaded automatically"):
        eotdl.download_dataset(ds)


@pytest.mark.parametrize("on_disk", ["2018-01-05.npy", "2018-01-5.npy"])
def test_dynamicen_accepts_padded_and_unpadded_days(tmp_path, on_disk):
    from pangaea.datasets.utae_dynamicen import image_path

    (tmp_path / "planet").mkdir()
    (tmp_path / "planet" / on_disk).touch()
    assert image_path(str(tmp_path), "planet", "2018-01", 5).endswith(on_disk)
    with pytest.raises(FileNotFoundError):
        image_path(str(tmp_path), "planet", "2018-01", 6)
