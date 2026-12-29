import http.client
import os
import subprocess
import wave

import pytest

from sip.panel import Panel
from sip.voice import speech


def _ask(port, method="POST", path="/cmd", **headers):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request(method, path, body=b"stop" if method == "POST" else None, headers={k.replace("_", "-"): v for k, v in headers.items()})
    status = c.getresponse().status
    c.close()
    return status


@pytest.fixture
def make(monkeypatch):
    panels = []

    def _make(bind="127.0.0.1"):
        monkeypatch.setenv("SIP_PANEL_HOST", bind)
        got = []
        p = Panel(got.append, port=0)
        panels.append(p)
        return p.server.server_port, got
    yield _make
    for p in panels:
        p.close()


def test_panel_accepts_its_own_page_and_local_tools(make):
    port, got = make()
    for host in (f"127.0.0.1:{port}", f"localhost:{port}"):
        assert _ask(port, Host=host, Origin=f"http://{host}") == 204
    assert _ask(port) == 204
    assert _ask(port, "GET", "/state") == 200
    assert got == ["stop"] * 3


def test_panel_refuses_other_websites(make):
    port, got = make()
    assert _ask(port, Origin="https://evil.example") == 403
    assert _ask(port, Origin="null") == 403
    assert _ask(port, Host=f"evil.example:{port}", Origin=f"http://evil.example:{port}") == 403   # DNS rebinding
    assert _ask(port, "GET", "/state", Host="evil.example") == 403
    assert _ask(port, "GET", "/frame/front.jpg", Host="evil.example") == 403
    assert got == []


def test_cloud_demo_panel_works_behind_its_tunnel(make):
    port, got = make("0.0.0.0")
    assert _ask(port, Host="demo.modal.host", Origin="https://demo.modal.host") == 204
    assert _ask(port, Host="internal:8765", X_Forwarded_Host="demo.modal.host", Origin="https://demo.modal.host") == 204
    assert _ask(port, Host="demo.modal.host", Origin="https://evil.example") == 403
    assert len(got) == 2


def test_spoken_text_is_never_part_of_the_script(monkeypatch):
    calls = []
    monkeypatch.setattr(speech.os, "name", "nt")
    monkeypatch.setattr(speech.subprocess, "run", lambda a, **k: calls.append((a, k["env"])) or subprocess.CompletedProcess(a, 1))
    text = "hi\u2019); calc; (\u2019 '); calc; ('"
    assert speech._offline(text) is False   # the voice failed, so say so
    args, env = calls[0]
    assert "calc" not in " ".join(args) and env["SIP_TTS_TEXT"] == text


@pytest.mark.skipif(os.name != "nt", reason="Windows voice")
def test_hostile_text_is_only_spoken(tmp_path, monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    hit, out = tmp_path / "hit.txt", tmp_path / "it's.wav"
    text = "Hello\u2019); Set-Content -Path \"%s\" -Value x; $s.Speak(\u2019there $(1+1)" % hit
    assert speech.synth_wav(text, str(out))
    assert not hit.exists()
    with wave.open(str(out)) as w:
        assert w.getnframes() > 1000
