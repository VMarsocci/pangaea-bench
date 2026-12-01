"""Download PANGAEA-ready datasets hosted on EOTDL (https://www.eotdl.com).

EOTDL needs a (free) account for every download. Authentication, in order:

1. the ``EOTDL_API_KEY`` environment variable (API key from your EOTDL profile);
2. the credentials saved by ``eotdl auth login`` in ``~/.cache/eotdl/creds.json``.

This is a small streaming client for the EOTDL REST API, used instead of the ``eotdl``
package: that package reads every file fully into memory before writing it (the datasets
here are 40-90 GB) and opens a browser login when no credentials are found, which
would hang a training job.

Files go to a hidden ``.<name>.eotdl-partial`` directory next to the target directory,
which is renamed to the target only when every file has been downloaded and verified.
A crashed or interrupted download therefore never leaves a half-filled ``root_path``
(the datasets only call ``download()`` when ``root_path`` is missing) and simply resumes
on the next run. A file lock lets one process download while the others
(e.g. torchrun ranks) wait.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

import pyarrow.parquet as pq
import requests
from tqdm import tqdm

API_URL = "https://api.eotdl.com/"
CREDS_PATH = Path.home() / ".cache" / "eotdl" / "creds.json"
CHUNK = 8 * 1024 * 1024
RETRIES = 4


class EOTDLAuthError(RuntimeError):
    pass


_local = threading.local()


def thread_session() -> requests.Session:
    """One requests.Session per thread (sessions are not guaranteed to be thread-safe)."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    return _local.session


def auth_help(dataset: str) -> str:
    return (
        f"{dataset} is downloaded from EOTDL (https://www.eotdl.com), which needs a free account.\n"
        "  1. Sign up at https://www.eotdl.com and copy the API key from your profile.\n"
        "  2. export EOTDL_API_KEY=<your key>   (or run `uvx eotdl auth login` once)\n"
        "Alternatively, download the dataset yourself and set dataset.root_path=/path/to/it."
    )


def api_url() -> str:
    url = os.environ.get("EOTDL_API_URL", API_URL)
    return url if url.endswith("/") else url + "/"


def auth_headers() -> dict[str, str]:
    key = os.environ.get("EOTDL_API_KEY")
    if key:
        return {"X-API-Key": key}
    if CREDS_PATH.exists():
        try:
            creds = json.loads(CREDS_PATH.read_text())
        except (OSError, json.JSONDecodeError):
            creds = {}
        if creds.get("api_key"):
            return {"X-API-Key": creds["api_key"]}
        if creds.get("id_token"):
            return {"Authorization": "Bearer " + creds["id_token"]}
    raise EOTDLAuthError("no EOTDL credentials found")


def _get(session: requests.Session, url: str, **kw) -> requests.Response:
    for attempt in range(RETRIES):
        try:
            r = session.get(url, timeout=60, **kw)
        except requests.RequestException:
            if attempt == RETRIES - 1:
                raise
        else:
            if r.status_code in (401, 403):
                raise EOTDLAuthError(f"EOTDL refused the request ({r.status_code}): {r.text[:200]}")
            if r.status_code < 500:
                r.raise_for_status()
                return r
            if attempt == RETRIES - 1:
                r.raise_for_status()
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def dataset_info(session: requests.Session, name: str) -> dict:
    r = session.get(api_url() + "datasets", params={"name": name}, timeout=60)
    if r.status_code == 404:
        raise FileNotFoundError(f"EOTDL has no dataset named {name!r}")
    r.raise_for_status()
    info = r.json()
    if not isinstance(info, dict) or "id" not in info:
        raise FileNotFoundError(f"EOTDL has no dataset named {name!r}")
    return info


def presigned_url(session: requests.Session, dataset_id: str, file_name: str, headers) -> str:
    url = f"{api_url()}datasets/{dataset_id}/stage/{file_name}"
    return _get(session, url, headers=headers).json()["presigned_url"]


def safe_relpath(name: str) -> PurePosixPath:
    """Reject absolute paths and '..' in names coming from the remote catalogue."""
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise ValueError(f"unsafe file name in EOTDL catalogue: {name!r}")
    return p


def list_files(session: requests.Session, info: dict, headers, version: int | None = None,
               workdir: Path | None = None) -> list[dict]:
    """Files of a dataset version: [{"name", "size", "checksum"}], from its STAC catalogue."""
    versions = sorted(v["version_id"] for v in info["versions"])
    version = versions[-1] if version is None else version
    if version not in versions:
        raise ValueError(f"{info['name']} has no version {version} (available: {versions})")
    url = presigned_url(session, info["id"], f"catalog.v{version}.parquet", headers)
    workdir = workdir or Path.cwd()
    workdir.mkdir(parents=True, exist_ok=True)
    catalog = workdir / f"catalog.v{version}.parquet"
    catalog.write_bytes(_get(session, url).content)
    files = []
    for row in pq.read_table(catalog, columns=["assets"]).to_pylist():
        for asset in (row["assets"] or {}).values():
            href = (asset or {}).get("href") or ""
            if "/stage/" not in href:
                continue  # README / external links: not part of the data
            files.append({"name": href.split("/stage/", 1)[1], "size": asset.get("size"),
                          "checksum": asset.get("checksum")})
    return files


def common_dir(names: list[str]) -> str:
    """Leading directory shared by all names ('' if none), e.g. 'DynamicEarthNet'."""
    parts = [PurePosixPath(n).parts[:-1] for n in names]
    if not parts:
        return ""
    prefix = []
    for level in zip(*parts):
        if len(set(level)) != 1:
            break
        prefix.append(level[0])
    return "/".join(prefix)


def select(files: list[dict], subdir: str = "") -> list[tuple[dict, PurePosixPath]]:
    """(file, path relative to the target dir) for the files under ``subdir``.

    A top-level directory shared by every file (e.g. the dataset name) is stripped first,
    so the result does not depend on how the dataset was uploaded.
    """
    prefix = common_dir([f["name"] for f in files])
    out = []
    for f in files:
        rel = safe_relpath(f["name"])
        if prefix:
            rel = rel.relative_to(prefix)
        if subdir:
            if rel.parts[: len(PurePosixPath(subdir).parts)] != PurePosixPath(subdir).parts:
                continue
            rel = rel.relative_to(subdir)
        out.append((f, rel))
    return out


def sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def is_complete(path: Path, size) -> bool:
    return path.exists() and (size is None or path.stat().st_size == size)


def download_file(dataset_id: str, f: dict, dest: Path, headers) -> None:
    if is_complete(dest, f["size"]):
        return
    session = thread_session()
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(RETRIES):
        try:
            url = presigned_url(session, dataset_id, f["name"], headers)  # expires: fetch per try
            h = hashlib.sha1()
            with session.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(part, "wb") as out:
                    for chunk in r.iter_content(CHUNK):
                        out.write(chunk)
                        h.update(chunk)
            if f["size"] is not None and part.stat().st_size != f["size"]:
                raise OSError(f"size mismatch ({part.stat().st_size} != {f['size']})")
            if f["checksum"] and h.hexdigest() != f["checksum"]:
                raise OSError("checksum mismatch")
            part.replace(dest)
            return
        except EOTDLAuthError:
            raise
        except (requests.RequestException, OSError) as e:
            if attempt == RETRIES - 1:
                raise RuntimeError(f"failed to download {f['name']} from EOTDL: {e}") from e
            time.sleep(2**attempt)


@contextmanager
def file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def download_eotdl_dataset(name: str, target: str | os.PathLike, *, subdir: str = "",
                           version: int | None = None, workers: int | None = None) -> Path:
    """Download EOTDL dataset ``name`` (only ``subdir`` of it, if given) into ``target``.

    Returns ``target``. Does nothing if ``target`` already exists.
    """
    target = Path(target)
    staging = target.parent / f".{target.name}.eotdl-partial"
    with file_lock(target.parent / f".{target.name}.eotdl.lock"):
        if target.exists():  # another process finished while we waited
            return target
        try:
            headers = auth_headers()
        except EOTDLAuthError as e:
            raise EOTDLAuthError(auth_help(name)) from e
        workers = workers or int(os.environ.get("EOTDL_DOWNLOAD_WORKERS", 8))
        with requests.Session() as session:
            info = dataset_info(session, name)
            files = select(list_files(session, info, headers, version, staging / ".catalog"), subdir)
            if not files:
                raise FileNotFoundError(f"no files under {subdir!r} in EOTDL dataset {name!r}")
            total = sum(f["size"] or 0 for f, _ in files)
            print(f"Downloading {name}{'/' + subdir if subdir else ''} from EOTDL: "
                  f"{len(files)} files, {total / 1e9:.1f} GB -> {target}")
            with ThreadPoolExecutor(max_workers=workers) as pool, \
                    tqdm(total=total, unit="B", unit_scale=True, desc=name) as bar:
                jobs = {pool.submit(download_file, info["id"], f, staging / rel, headers): f
                        for f, rel in files}
                for job in as_completed(jobs):
                    job.result()
                    bar.update(jobs[job]["size"] or 0)
        shutil.rmtree(staging / ".catalog", ignore_errors=True)
        staging.replace(target)
    return target


def parse_url(url: str) -> tuple[str, str]:
    """'eotdl://Five-Billion-Pixels/cropped' -> ('Five-Billion-Pixels', 'cropped')."""
    if not isinstance(url, str) or not url.startswith("eotdl://"):
        raise ValueError(f"expected download_url of the form eotdl://<dataset>[/<subdir>], got {url!r}")
    name, _, subdir = url[len("eotdl://"):].strip("/").partition("/")
    return name, subdir


def download_dataset(dataset) -> None:
    """``download()`` implementation for datasets whose ``download_url`` is ``eotdl://...``."""
    url = getattr(dataset, "download_url", None)
    if not (isinstance(url, str) and url.startswith("eotdl://")):
        raise FileNotFoundError(
            f"{dataset.root_path} does not exist and {dataset.dataset_name} cannot be downloaded "
            "automatically (see DATASET_GUIDE.md). Set dataset.root_path to your copy."
        )
    if not getattr(dataset, "auto_download", False):
        raise FileNotFoundError(
            f"{dataset.root_path} does not exist. Set dataset.root_path to your copy of "
            f"{dataset.dataset_name}, or dataset.auto_download=true to download it from EOTDL."
        )
    name, subdir = parse_url(dataset.download_url)
    download_eotdl_dataset(name, dataset.root_path, subdir=subdir)
