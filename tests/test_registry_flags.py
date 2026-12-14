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


# ---- review fixes ----

@pytest.mark.parametrize("name", ["cam.mts", "cam.m2ts", "phone.3gp", "rec.ts", "old.ogv", "q.qt"])
def test_every_video_the_dropdown_lists_is_accepted(tmp_path, name):
    clip = tmp_path / name
    clip.write_bytes(b"x")
    assert lv.folder_paths.filter_files_content_types([name], ["video"]) or name.rsplit(".", 1)[1] in lv.VIDEO_EXTS
    assert lv._sources("path / URL", path=str(clip)) == [str(clip)]


def test_redirect_to_ftp_is_refused():
    handler = lv._PublicOnlyRedirect()
    req = urllib.request.Request("http://example.com/a.mp4")
    with patch.object(lv.socket, "getaddrinfo", return_value=_addr("93.184.216.34")):
        with pytest.raises(RuntimeError, match="http"):
            handler.redirect_request(req, MagicMock(), 302, "Found", {}, "ftp://example.com/a.mp4")


def test_rebinding_host_is_refused_and_nothing_written(tmp_path):
    import socketserver
    import threading

    class H(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.recv(1024)
            self.request.sendall(b"HTTP/1.0 200 OK\r\nContent-Length: 3\r\n\r\nabc")

    srv = socketserver.TCPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    answers = iter([_addr("93.184.216.34")])
    real = lv.socket.getaddrinfo

    def fake(host, *a, **k):
        if host == "rebind.example.com":
            got = next(answers, None)
            if got is None:   # the connect-time lookup: now it points at the local server
                return [(2, 1, 6, "", ("127.0.0.1", a[0]))]
            return got
        return real(host, *a, **k)

    try:
        with patch.object(lv.socket, "getaddrinfo", side_effect=fake), \
             patch("socket.getaddrinfo", side_effect=fake), \
             patch.object(urllib.request, "getproxies", return_value={}):
            with pytest.raises(RuntimeError, match="private network"):
                lv._download(f"http://rebind.example.com:{port}/a.mp4")
    finally:
        srv.shutdown()
        srv.server_close()
    folder = tmp_path / lv.DOWNLOADS
    assert not folder.exists() or not [p for p in folder.iterdir() if p.stat().st_size or p.suffix != ".part"]


def test_folder_link_pointing_outside_is_dropped(tmp_path, monkeypatch):
    folder = tmp_path / "vids"
    folder.mkdir()
    (folder / "a.mp4").write_bytes(b"x")
    (folder / "b.mp4").write_bytes(b"x")
    outside = tmp_path / "outside"
    outside.mkdir()
    real = os.path.realpath

    def fake(p, *a, **k):
        return str(outside / "secret.mp4") if os.path.basename(p) == "b.mp4" else real(p, *a, **k)

    monkeypatch.setattr(lv.os.path, "realpath", fake)
    got = lv._sources("folder", folder=str(folder))
    assert [os.path.basename(p) for p in got] == ["a.mp4"]


@pytest.mark.parametrize("p", ["\\\\host\\share\\a.mp4", "//host/share/a.mp4", "\\\\?\\UNC\\host\\share\\a.mp4",
                               "\\\\.\\pipe\\x.mp4"])
def test_unc_paths_refused_by_load_video(p):
    with patch.object(os.path, "isfile", side_effect=AssertionError("touched the disk")):
        with pytest.raises(RuntimeError, match="network|UNC"):
            lv._sources("path / URL", path=p)
        with pytest.raises(RuntimeError, match="network|UNC"):
            lv._sources("folder", folder=p)


def test_unc_picked_video_refused(monkeypatch):
    monkeypatch.setattr(lv.folder_paths, "get_annotated_filepath", lambda n: n)
    with pytest.raises(RuntimeError, match="network|UNC"):
        lv._sources("upload", video="\\\\host\\share\\a.mp4")


@pytest.mark.parametrize("p", ["\\\\host\\share\\a.png", "//host/share/a.png", "\\\\?\\UNC\\host\\s\\a.png"])
def test_unc_paths_refused_by_image_loader(p):
    with patch.object(os.path, "isfile", side_effect=AssertionError("touched the disk")):
        with pytest.raises(RuntimeError, match="network|UNC"):
            il._load(p, {})
    with patch("builtins.open", side_effect=AssertionError("read it")):
        il.LunaImageLoader.IS_CHANGED(p, 1)
