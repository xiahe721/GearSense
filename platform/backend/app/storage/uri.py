from __future__ import annotations

import os
import re
from pathlib import Path
from urllib.parse import unquote, urlparse

# "/C:/data" -> drive-letter path that lost its root slash when it was URI-encoded
_WINDOWS_DRIVE = re.compile(r"^/(?P<drive>[A-Za-z]:)(?P<sep>[/\\]|$)")


def path_from_uri(value: str | os.PathLike[str], *, windows: bool | None = None) -> Path:
    """Turn a stored dataset location into a local path.

    Values come from ``Path.as_uri()`` (``file:///...``) or from the API as a
    plain path, so both forms are accepted.  ``Path(unquote(urlparse(uri).path))``
    is *not* enough on Windows: ``C:\\data`` is rendered as ``file:///C:/data``,
    which leaves the URI path ``/C:/data``.  On Windows ``Path("/C:/data")`` is a
    drive-less rooted path (``\\C:\\data``, i.e. "C:\\data" relative to the root of
    the current drive), which never exists -- that is the ``"\\"+C:\\...`` path in
    the bug reports.  Percent escapes and ``file://host/share`` (UNC) authorities
    are handled here as well.

    ``windows`` is inferred from the running platform; tests pass it explicitly
    to exercise Windows semantics on any host.
    """
    text = os.fspath(value)
    if not text.lower().startswith("file:"):
        return Path(text)
    parsed = urlparse(text)
    is_windows = os.name == "nt" if windows is None else windows
    authority = unquote(parsed.netloc)
    path = unquote(parsed.path)
    if authority and authority.lower() != "localhost":
        if re.fullmatch(r"[A-Za-z]:", authority):
            path = f"{authority}{path}"  # file://C:/data
        else:
            path = f"//{authority}{path}"  # file://server/share/data (UNC)
    elif is_windows:
        match = _WINDOWS_DRIVE.match(path)
        if match:
            path = path[1:]  # file:///C:/data -> C:/data
    return Path(path)