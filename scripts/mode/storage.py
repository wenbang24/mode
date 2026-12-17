"""Local JSON/JSONL files and Google Drive sync."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def completed_records(path, key="case_id"):
    return {row[key]: row for row in read_jsonl(path) if key in row}


def _remote_join(left, right):
    return f"{left.rstrip('/')}/{right.lstrip('/')}"


def _excluded_path(relative):
    return any(part in {"checkpoint", "checkpoints", "epochs"} for part in Path(relative).parts)


def drive_put_file(files, parent_id: str, name: str, local_path, media) -> str:
    """Create or overwrite one Drive file in place; returns the file id."""
    escaped = name.replace("\\", "\\\\").replace("'", "\\'")
    result = files.list(
        q=f"name = '{escaped}' and '{parent_id}' in parents and trashed = false",
        fields="files(id)",
        supportsAllDrives=True,
        includeItemsFromAllDrives=True,
    ).execute()
    matches = result.get("files", [])
    if len(matches) > 1:
        raise ValueError(
            f"multiple Drive files named {name!r} under {parent_id!r}; "
            "delete the duplicates first"
        )
    if matches:
        uploaded = files.update(
            fileId=matches[0]["id"],
            media_body=media,
            fields="id",
            supportsAllDrives=True,
        ).execute()
    else:
        uploaded = files.create(
            body={"name": name, "parents": [parent_id]},
            media_body=media,
            fields="id",
            supportsAllDrives=True,
        ).execute()
    return uploaded["id"]


def drive_filesystem(**kwargs):
    """GoogleDriveFileSystem whose put_file overwrites by name instead of
    blindly creating a duplicate (and which never touches the dir cache that
    ``use_listings_cache=False`` disables)."""
    from gdrive_fsspec import GoogleDriveFileSystem
    from googleapiclient.http import MediaFileUpload

    class _DriveFileSystem(GoogleDriveFileSystem):
        def put_file(self, lpath, rpath, **kwargs):
            rpath = self._strip_protocol(rpath)
            parent = self._parent(rpath)
            if parent and not self.exists(parent):
                raise FileNotFoundError(parent)
            parent_id = self.root_file_id if not parent else self.info(parent)["id"]
            name = rpath.rsplit("/", 1)[-1]
            media = MediaFileUpload(
                str(lpath), mimetype="application/octet-stream", resumable=True
            )
            return drive_put_file(self.files, parent_id, name, lpath, media)

    options = {
        "use_listings_cache": False,
        "skip_instance_cache": True,
        "auth_kwargs": {"use_local_webserver": False},
    }
    options.update(kwargs)
    return _DriveFileSystem(**options)


def upload_tree(fs, local_dir, remote_dir, *, exclude_top_level=()):
    if fs is None:
        return False
    local_dir = Path(local_dir)
    fs.makedirs(remote_dir, exist_ok=True)
    files = [path for path in local_dir.rglob("*") if path.is_file()
             and path.relative_to(local_dir).parts[0] not in exclude_top_level
             and not _excluded_path(path.relative_to(local_dir))]
    files.sort(key=lambda path: (
        path.name == "done.json",
        path == local_dir / "done.json",
        path.as_posix(),
    ))
    for path in files:
        relative = path.relative_to(local_dir).as_posix()
        destination = _remote_join(remote_dir, relative)
        fs.makedirs(str(Path(destination).parent).replace("\\", "/"), exist_ok=True)
        fs.put_file(str(path), destination)
    return True


def finish_step(step_dir, metadata, fs=None, drive_folder=None):
    step_dir = Path(step_dir)
    write_json(step_dir / "done.json", metadata)
    if fs is not None and drive_folder:
        upload_tree(fs, step_dir, drive_folder)
    return step_dir
