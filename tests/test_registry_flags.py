"""Registry flags: a typed link is fetched only from the public internet; a typed path opens only media."""
import importlib
import os
import urllib.request
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from test_registration import load_pack

PACK = load_pack()
lv = importlib.import_module(PACK.__name__ + ".load_video")
il = importlib.import_module(PACK.__name__ + ".image_loader")


def _addr(ip):
    fam = 10 if ":" in ip else 2
    return [(fam, 1, 6, "", (ip, 0))]


@pytest.fixture(autouse=True)
def _dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(lv.folder_paths, "get_input_directory", lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(il.folder_paths, "get_input_directory", lambda *a, **k: str(tmp_path))


@pytest.mark.parametrize("url,ip", [
    ("http://localhost/a.mp4", "127.0.0.1"),
    ("http://127.0.0.1/a.mp4", "127.0.0.1"),
    ("http://10.0.0.5/a.mp4", "10.0.0.5"),
    ("http://192.168.1.2/a.mp4", "192.168.1.2"),
    ("http://169.254.169.254/latest/meta-data", "169.254.169.254"),
    ("http://[::1]/a.mp4", "::1"),
    ("http://0.0.0.0/a.mp4", "0.0.0.0"),
    ("http://224.0.0.1/a.mp4", "224.0.0.1"),
])
def test_private_links_are_refused(url, ip):
    with patch.object(lv.socket, "getaddrinfo", return_value=_addr(ip)), \
         patch.object(urllib.request.OpenerDirector, "open") as opened:
        with pytest.raises(RuntimeError, match="points to this computer or a private network"):
            lv._download(url)
        opened.assert_not_called()


def test_one_private_address_among_public_refuses():
    both = _addr("93.184.216.34") + _addr("127.0.0.1")
    with patch.object(lv.socket, "getaddrinfo", return_value=both):
        with pytest.raises(RuntimeError, match="private network"):
            lv._check_public("http://example.com/a.mp4")


def test_unresolvable_host_is_refused():
    with patch.object(lv.socket, "getaddrinfo", side_effect=OSError("nope")):
        with pytest.raises(RuntimeError, match="private network|resolve"):
            lv._check_public("http://nonexistent.invalid/a.mp4")


def test_redirect_to_loopback_is_refused():
    handler = lv._PublicOnlyRedirect()
    req = urllib.request.Request("http://example.com/a.mp4")
    with patch.object(lv.socket, "getaddrinfo", return_value=_addr("127.0.0.1")):
        with pytest.raises(RuntimeError, match="private network"):
            handler.redirect_request(req, MagicMock(), 302, "Found", {}, "http://127.0.0.1/secret")


def test_redirect_to_public_is_followed():
    handler = lv._PublicOnlyRedirect()
    req = urllib.request.Request("http://example.com/a.mp4")
    with patch.object(lv.socket, "getaddrinfo", return_value=_addr("93.184.216.34")):
        new = handler.redirect_request(req, MagicMock(), 302, "Found", {}, "http://cdn.example.com/b.mp4")
    assert new.full_url == "http://cdn.example.com/b.mp4"


def test_public_link_downloads(tmp_path):
    resp = MagicMock()
    resp.headers = {"Content-Length": "3"}
    resp.read.side_effect = [b"abc", b""]
    resp.__enter__.return_value = resp
    with patch.object(lv.socket, "getaddrinfo", return_value=_addr("93.184.216.34")), \
         patch.object(urllib.request.OpenerDirector, "open", return_value=resp):
        dest = lv._download("https://example.com/clip.mp4")
    assert open(dest, "rb").read() == b"abc"


def test_absolute_non_video_path_is_refused(tmp_path):
    secret = tmp_path / "secrets.txt"
    secret.write_text("x")
    with pytest.raises(RuntimeError, match="secrets.txt"):
        lv._sources("path / URL", path=str(secret))


def test_absolute_video_path_still_works(tmp_path):
    clip = tmp_path / "a.mp4"
    clip.write_bytes(b"x")
    assert lv._sources("path / URL", path=str(clip)) == [str(clip)]


def test_picked_video_must_be_video(tmp_path, monkeypatch):
    f = tmp_path / "x.txt"
    f.write_text("x")
    monkeypatch.setattr(lv.folder_paths, "get_annotated_filepath", lambda n: str(f))
    with pytest.raises(RuntimeError, match="x.txt"):
        lv._sources("upload", video="x.txt")


def test_image_loader_refuses_absolute_non_image(tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text("x")
    with pytest.raises(RuntimeError, match="notes.txt"):
        il._load(str(f), {})


def test_image_loader_still_loads_absolute_image(tmp_path):
    p = tmp_path / "a.png"
    Image.new("RGB", (4, 4)).save(p)
    t, size, _ = il._load(str(p), {})
    assert size == (4, 4)


def test_image_loader_is_changed_does_not_read_non_image(tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text("x")
    with patch("builtins.open", side_effect=AssertionError("read a non-image")):
        il.LunaImageLoader.IS_CHANGED(str(f), 1)
