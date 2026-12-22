"""本地服务接口（M3）。"""
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from nyasub.server.app import create_app  # noqa: E402

from . import fakellm  # noqa: E402

PROJECT = {
    "llm": {"mode": "api", "model": "fake", "api_key_env": "NYASUB_TEST_KEY"},
    "asr": {"enabled": False},
    "ocr": {"enabled": False},
    "render": {"profiles": [
        {"name": "bilingual", "layers": [{"role": "translation", "style": "main"},
                                          {"role": "original", "show": "auto", "style": "sub"}]},
        {"name": "learn", "filename": "{stem}.learn.{ext}",
         "layers": [{"role": "original", "style": "orig_main", "annotate": {"kind": "furigana", "scope": "all"}}]},
    ]},
}


@pytest.fixture
def client(monkeypatch):
    fakellm.install(monkeypatch)
    with TestClient(create_app()) as c:
        yield c


def wait_job(client, pid, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        job = client.get(f"/api/projects/{pid}").json()["job"]
        if job and job["status"] != "running":
            return job
        time.sleep(0.2)
    raise TimeoutError


def opened(client, sample):
    s = client.post("/api/projects", json={"path": str(sample)}).json()
    pid = s["id"]
    r = client.put(f"/api/projects/{pid}/config", json={"project": PROJECT})
    assert r.status_code == 200, r.text
    return pid, r.json()


def test_open_run_and_data(client, sample):
    pid, put = opened(client, sample)
    assert all(st["status"] in ("missing", "off") for st in put["plan"])  # 语音 / 画面字关着的显示“未启用”
    assert [p["id"] for p in client.get("/api/projects").json()] == [pid]

    with client.websocket_connect(f"/ws/projects/{pid}") as ws:
        assert ws.receive_json()["type"] == "hello"
        assert client.post(f"/api/projects/{pid}/run", json={}).json()["started"]
        seen = []
        while True:
            ev = ws.receive_json()
            seen.append(ev)
            if ev["type"] == "job":
                break
    assert ev["status"] == "done"
    assert any(e["type"] == "stage" and e["name"] == "translate" and e["status"] == "done" for e in seen)
    assert any(e["type"] == "log" for e in seen)

    s = client.get(f"/api/projects/{pid}").json()
    assert {st["stage"]: st["status"] for st in s["plan"]}["annotate"] == "done"
    assert s["proxy"] == "direct"  # 样片是 H.264 mp4，浏览器能直接播

    data = client.get(f"/api/projects/{pid}/data").json()
    assert data["src"] == "ja" and len(data["cues"]) == 4 and len(data["subs"]) == 4
    assert data["tokens"]["q1"]["orig"]

    prev = client.get(f"/api/projects/{pid}/preview", params={"profile": "learn"}).json()
    assert prev["profile"] == "learn" and prev["py"] == 1080
    row = prev["items"][0]["rows"][0]
    assert any(rt for _, rt in row["chunks"]) and prev["items"][0]["margin_v"] >= 46


def test_config_change_marks_stale(client, sample):
    pid, _ = opened(client, sample)
    client.post(f"/api/projects/{pid}/run", json={})
    assert wait_job(client, pid)["status"] == "done"
    changed = dict(PROJECT, project={"context": "换一个节目说明"})
    plan = {st["stage"]: st["status"] for st in client.put(f"/api/projects/{pid}/config", json={"project": changed}).json()["plan"]}
    assert plan["fuse"] == "done" and plan["translate"] == "stale" and plan["annotate"] == "stale"
    bad = client.put(f"/api/projects/{pid}/config", json={"project": {"asr": {"device": "tpu"}}})
    assert bad.status_code == 400


def test_edit_reading_export(client, sample, isolated_home):
    pid, _ = opened(client, sample)
    client.post(f"/api/projects/{pid}/run", json={})
    wait_job(client, pid)

    r = client.patch(f"/api/projects/{pid}/cues/q1", json={"tr": {"zh-Hans": "青森县西端"}, "review": "ok"}).json()
    assert r["cue"]["tr"]["zh-Hans"]["text"] == "青森县西端" and r["cue"]["review"] == "ok"
    assert r["tokens"]["tr"]["zh-Hans"]  # 改过的译文重新注了音

    r = client.post(f"/api/projects/{pid}/readings", json={"lang": "ja", "src": "深浦町", "reading": "ふかうらちょう"})
    assert r.status_code == 200 and (isolated_home / "readings.json").exists()
    prev = client.get(f"/api/projects/{pid}/preview", params={"profile": "learn"}).json()
    assert any(rt == "ふかうらちょう" for it in prev["items"] for row in it.get("rows", []) for _, rt in row["chunks"])

    files = client.post(f"/api/projects/{pid}/export", json={"profiles": ["learn"]}).json()["files"]
    assert files == ["sample.learn.ass"] and sample.with_name("sample.learn.ass").exists()


def test_media_and_retranslate(client, sample):
    pid, _ = opened(client, sample)
    client.post(f"/api/projects/{pid}/run", json={})
    wait_job(client, pid)
    r = client.get(f"/api/projects/{pid}/media/video", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100
    peaks = client.get(f"/api/projects/{pid}/media/peaks").json()
    assert len(peaks["peaks"]) > 1000

    fakellm_alts = {"alts": ["甲", "乙", "丙"]}
    from nyasub.llm import client as llm_client

    llm_client.LLM._call = lambda self, s, u, images=None: fakellm_alts
    r = client.post(f"/api/projects/{pid}/cues/q1/retranslate", json={"instruction": "更口语"}).json()
    assert [a["tr"] for a in r["alts"]] == ["甲", "乙", "丙"]  # 只给译文时原文保持不变
    orig = r["alts"][0]["orig"]
    # 重新分段：原文只动“｜”的位置；改了原文的字就不采用它的原文
    flat = orig.replace("\n", "")
    fakellm_alts["alts"] = [{"orig": flat[:4] + "｜" + flat[4:], "tr": "甲｜乙"}, {"orig": "别的字｜x", "tr": "丙｜丁"}]
    r = client.post(f"/api/projects/{pid}/cues/q1/retranslate", json={"instruction": "分段"}).json()
    assert r["alts"][0] == {"orig": flat[:4] + "｜" + flat[4:], "tr": "甲｜乙"}
    assert r["alts"][1] == {"orig": orig, "tr": "丙 丁"}

    # 用户手动改过原文：重译以改后的原文为准，来源只当时间和语境参考
    seen = {}

    def call(self, s, u, images=None):
        seen["system"], seen["user"] = s, u
        return {"alts": ["甲"]}
    llm_client.LLM._call = call
    client.post(f"/api/projects/{pid}/cues/q1/retranslate", json={"instruction": "不改原文时"})
    assert "手动改过" not in seen["system"] and "## 本条的来源" in seen["user"]
    client.patch(f"/api/projects/{pid}/cues/q1", json={"orig": "改过的原文"})
    client.post(f"/api/projects/{pid}/cues/q1/retranslate", json={"instruction": "改了原文后"})
    assert "原文是用户手动改过的" in seen["system"] and "改过的原文" in seen["user"]
    assert "## 本条改之前的来源（只看时间和语境，内容以原文为准）" in seen["user"]


def test_token_required(sample):
    with TestClient(create_app("secret")) as c:
        assert c.get("/api/health").status_code == 401
        assert c.get("/api/health", headers={"x-nyasub-token": "secret"}).status_code == 200


def test_shutdown_closes_websockets(client):
    with client.websocket_connect("/ws/projects/_components") as ws:
        assert ws.receive_json()["type"] == "hello"
        assert client.post("/api/shutdown").json()["ok"]
        with pytest.raises(Exception):  # 服务端主动关闭了连接
            ws.receive_json()


def test_split_merge_insert_undo(client, sample):
    pid, _ = opened(client, sample)
    client.post(f"/api/projects/{pid}/run", json={})
    wait_job(client, pid)
    ids = lambda: [c["id"] for c in client.get(f"/api/projects/{pid}/data").json()["cues"]]
    assert ids() == ["q1", "q2", "q3", "q4"]

    r = client.post(f"/api/projects/{pid}/cues/q1/split", json={"at": 4.0})
    assert r.status_code == 200 and r.json()["cue"]["id"] == "q1a"
    assert ids() == ["q1a", "q1b", "q2", "q3", "q4"]
    assert client.post(f"/api/projects/{pid}/cues/q1/split", json={"at": 4.0}).status_code == 404  # q1 已经不存在
    assert client.post(f"/api/projects/{pid}/cues/q2/split", json={"at": 0.1}).status_code == 400

    client.post(f"/api/projects/{pid}/cues/q3/merge")
    assert ids() == ["q1a", "q1b", "q2", "q3"]
    r = client.post(f"/api/projects/{pid}/cues", json={"start": 36, "end": 38, "orig": "追加のセリフ"}).json()
    assert r["cue"]["id"] == "u1" and r["history"]["undo"] == 3
    # 插入的条目也会被注音、出现在预览里
    assert client.get(f"/api/projects/{pid}/data").json()["tokens"]["u1"]["orig"]

    client.post(f"/api/projects/{pid}/edits/undo")
    client.post(f"/api/projects/{pid}/edits/undo")
    assert ids() == ["q1a", "q1b", "q2", "q3", "q4"]
    client.post(f"/api/projects/{pid}/edits/redo")
    assert ids() == ["q1a", "q1b", "q2", "q3"]
    for _ in range(2):
        client.post(f"/api/projects/{pid}/edits/undo")
    assert ids() == ["q1", "q2", "q3", "q4"]
    assert client.post(f"/api/projects/{pid}/edits/undo").status_code == 400


def test_frame_jpeg(client, sample):
    pid, _ = opened(client, sample)
    r = client.get(f"/api/projects/{pid}/media/frame", params={"t": 9.5, "h": 180})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.content[:2] == b"\xff\xd8"


def test_glossary_and_readings_api(client, sample, isolated_home):
    pid, _ = opened(client, sample)
    client.post(f"/api/projects/{pid}/run", json={})
    wait_job(client, pid)
    g = client.get(f"/api/projects/{pid}/glossary").json()
    assert g["series"] == "" and g["terms"][0]["src"] == "深浦町" and g["terms"][0]["from"] == "sample"
    r = client.put(f"/api/projects/{pid}/glossary", json={"terms": g["terms"] + [{"src": "青森県", "tr": "青森县"}, {"src": " "}]}).json()
    assert [t["src"] for t in r["terms"]] == ["深浦町", "青森県"] and r["terms"][1]["from"] == "manual"
    assert {p["stage"]: p["status"] for p in r["plan"]}["translate"] == "stale"  # 术语改了要重新翻译

    rd = client.put(f"/api/projects/{pid}/readings", json={"global": [{"lang": "ja", "src": "深浦町", "reading": "ふかうらまち"}]}).json()
    assert rd["global"][0]["reading"] == "ふかうらまち" and (isolated_home / "readings.json").exists()
    assert client.get("/api/series").json() == []


def test_open_wizard_and_presets(client, sample):
    s = client.post("/api/projects", json={"path": str(sample)}).json()
    assert s["configured"] is False
    assert s["probe"]["has_audio"] and s["probe"]["external_subs"].endswith("sample.srt")
    ids = [p["id"] for p in client.get("/api/presets").json()]
    assert ids[0] == "documentary" and "lecture" in ids
    r = client.post(f"/api/projects/{s['id']}/setup", json={"preset": "lecture", "source": "ja", "targets": ["zh-Hans", "en"], "series": "测试"})
    assert r.status_code == 200, r.text
    eff = r.json()["config"]["effective"]
    assert eff["ocr"]["enabled"] is False and eff["project"]["targets"] == ["zh-Hans", "en"] and eff["project"]["preset"] == "lecture"
    assert eff["render"]["profiles"][0]["format"] == "srt"
    assert client.post("/api/projects", json={"path": str(sample)}).json()["configured"] is True


def test_edit_never_reruns_translation(client, sample):
    """上游配置改了（翻译过期）时编辑字幕，只重做注音，不会调大模型。"""
    pid, _ = opened(client, sample)
    client.post(f"/api/projects/{pid}/run", json={})
    wait_job(client, pid)
    client.put(f"/api/projects/{pid}/config", json={"project": dict(PROJECT, project={"context": "改了说明"})})
    assert {p["stage"]: p["status"] for p in client.get(f"/api/projects/{pid}/plan").json()}["translate"] == "stale"
    calls = len(fakellm.CALLS)
    r = client.patch(f"/api/projects/{pid}/cues/q1", json={"tr": {"zh-Hans": "改字"}})
    assert r.status_code == 200 and r.json()["cue"]["tr"]["zh-Hans"]["text"] == "改字"
    assert client.post(f"/api/projects/{pid}/cues/q2/split", json={"at": 14.0}).status_code == 200
    assert len(fakellm.CALLS) == calls


def test_reopen_keeps_custom_workdir(client, sample, tmp_path):
    """从“最近项目”再打开（不带项目目录）：沿用上次自定义的项目目录，不会变回视频旁边的默认目录。"""
    work = tmp_path / "elsewhere"
    pid = client.post("/api/projects", json={"path": str(sample), "workdir": str(work)}).json()["id"]
    assert client.post("/api/projects", json={"path": str(sample)}).json()["id"] == pid
    p = next(x for x in client.get("/api/projects").json() if x["id"] == pid)
    assert p["workdir"] == str(work)


def test_project_list_details_and_forget(client, sample):
    pid, _ = opened(client, sample)
    client.post(f"/api/projects/{pid}/run", json={})
    assert wait_job(client, pid)["status"] == "done"
    p = next(x for x in client.get("/api/projects").json() if x["id"] == pid)
    assert p["folder"] == sample.parent.name and p["duration"] == pytest.approx(40, abs=1)
    assert p["configured"] and p["reached"] and "sample.zh-Hans.ass" in p["outputs"] and not p["running"]
    assert all("-merged." not in f for f in p["outputs"])
    left = client.delete(f"/api/projects/{pid}").json()
    assert all(x["id"] != pid for x in left) and sample.exists()  # 只从列表去掉，文件还在


def test_restore_dropped_ocr(client, sample):
    """被误判成实物上的字丢掉的标题卡：一键恢复成说明，位置用它的框，顺手翻译；之后不再标成丢弃，可以撤销。"""
    from nyasub.core.store import ProjectDir, load_json, save_json
    from nyasub.llm import client as llm_client

    pid, _ = opened(client, sample)
    client.post(f"/api/projects/{pid}/run", json={})
    wait_job(client, pid)
    proj = ProjectDir(sample)
    ev = {"id": "o9", "start": 30.0, "end": 33.0, "text": "冬を食べる\nナマコ", "rect": [0.02, 0.75, 0.27, 0.99],
          "zone": "bottom", "score": 0.95, "lines": 2, "vertical": False, "kind": "scene"}
    save_json(proj.stage("ocr_refine.json"), [ev])
    fused = load_json(proj.stage("fuse.json"))
    fused["ocr_marks"] = {"o9": {"dropped": "scene"}}
    save_json(proj.stage("fuse.json"), fused)
    assert client.get(f"/api/projects/{pid}/data").json()["ocr"][0]["dropped"] == "scene"

    llm_client.LLM._call = lambda self, s, u, images=None: {"alts": ["冬日滋味｜海参"]}
    r = client.post(f"/api/projects/{pid}/ocr/o9/restore").json()
    cue = r["cue"]
    assert cue["id"] == "u1" and cue["type"] == "info" and cue["sources"] == ["o9"] and cue["onscreen"]
    assert cue["rect"] == ev["rect"] and cue["orig"]["text"] == "冬を食べる　ナマコ"
    assert cue["tr"]["zh-Hans"]["text"] == "冬日滋味 海参" and r["note"] is None
    data = client.get(f"/api/projects/{pid}/data").json()
    assert "dropped" not in data["ocr"][0]
    assert any(b["rect"] == ev["rect"] for b in data["hardsub"])  # 台词要让开它
    assert client.post(f"/api/projects/{pid}/ocr/o9/restore").status_code == 400  # 已经用上了
    assert client.post(f"/api/projects/{pid}/edits/undo").json()["changed"]["what"] == "恢复画面字"
    assert client.get(f"/api/projects/{pid}/data").json()["ocr"][0]["dropped"] == "scene"


def test_new_cue_from_any_source_and_attach(client, sample):
    """时间轴右键：一块语音 / 字幕新建成关联的字幕（已经用上的也可以，提示重复）；并入选中的字幕时原文按时间接上、
    时间放宽、来源加上、整句重译，一步撤销回到原样。"""
    from nyasub.core.store import ProjectDir, load_json, save_json
    from nyasub.llm import client as llm_client

    pid, _ = opened(client, sample)
    client.post(f"/api/projects/{pid}/run", json={})
    wait_job(client, pid)
    proj = ProjectDir(sample)
    asr = load_json(proj.stage("asr.json")) or {}
    asr["segments"] = [{"id": "a1", "start": 15.6, "end": 17.0, "text": "寒いからね"}]
    save_json(proj.stage("asr.json"), asr)
    llm_client.LLM._call = lambda self, s, u, images=None: {"alts": [{"orig": "寒いからね", "tr": "因为很冷嘛"}]}

    r = client.post(f"/api/projects/{pid}/sources/a1/cue").json()
    cue = r["cue"]
    assert cue["sources"] == ["a1"] and cue["type"] == "dialogue" and not cue["onscreen"]
    assert (cue["start"], cue["end"]) == (15.52, 17.35) and cue["orig"]["text"] == "寒いからね"
    assert cue["tr"]["zh-Hans"]["text"] == "因为很冷嘛" and r["note"] is None
    # 已经用在 q2 里的字幕：照样新建，提示重复
    r = client.post(f"/api/projects/{pid}/sources/c2/cue").json()
    assert r["cue"]["sources"] == ["c2"] and "#q2" in r["note"]
    assert client.post(f"/api/projects/{pid}/sources/zz/cue").status_code == 404
    assert client.post(f"/api/projects/{pid}/edits/undo").json()["changed"]["what"] == "从字幕轨新建字幕"
    assert client.post(f"/api/projects/{pid}/edits/undo").json()["changed"]["what"] == "从语音新建字幕"

    before = next(c for c in client.get(f"/api/projects/{pid}/data").json()["cues"] if c["id"] == "q2")
    llm_client.LLM._call = lambda self, s, u, images=None: {
        "alts": [{"orig": "冬になると海が荒れてね。｜寒いからね", "tr": "一到冬天海上就起风浪｜因为很冷嘛"}]}
    r = client.post(f"/api/projects/{pid}/cues/q2/attach", json={"source": "a1"}).json()
    cue = r["cue"]
    assert cue["orig"]["text"] == "冬になると海が荒れてね。｜寒いからね" and cue["sources"] == ["c2", "a1"]
    assert (cue["start"], cue["end"]) == (13.0, 17.0) and cue["review"] == "todo"
    assert cue["tr"]["zh-Hans"]["text"] == "一到冬天海上就起风浪｜因为很冷嘛"
    assert cue["parts"][0][0] == 13.0 and cue["parts"][1] == [15.6, 17.0]  # 每段时间按来源
    assert client.post(f"/api/projects/{pid}/cues/q2/attach", json={"source": "a1"}).status_code == 400
    assert client.post(f"/api/projects/{pid}/edits/undo").json()["changed"]["what"] == "并入语音 a1"
    after = next(c for c in client.get(f"/api/projects/{pid}/data").json()["cues"] if c["id"] == "q2")
    assert after["orig"] == before["orig"] and after["sources"] == ["c2"] and after["end"] == before["end"]

    # 用它替换原文（画面字省掉半句、语音才完整）：原文换成它的文字，时间不变，整句重译；已经关联的也可以
    llm_client.LLM._call = lambda self, s, u, images=None: {"alts": [{"orig": "寒いからね", "tr": "因为很冷嘛"}]}
    for _ in range(2):
        cue = client.post(f"/api/projects/{pid}/cues/q2/attach", json={"source": "a1", "mode": "replace"}).json()["cue"]
        assert cue["orig"]["text"] == "寒いからね" and cue["sources"] == ["c2", "a1"] and cue["review"] == "todo"
        assert (cue["start"], cue["end"]) == (before["start"], before["end"]) and cue["tr"]["zh-Hans"]["text"] == "因为很冷嘛"
    client.post(f"/api/projects/{pid}/edits/undo")
    client.post(f"/api/projects/{pid}/edits/undo")
    after = next(c for c in client.get(f"/api/projects/{pid}/data").json()["cues"] if c["id"] == "q2")
    assert after["orig"] == before["orig"] and after["sources"] == ["c2"]


def test_batch_review_is_one_undo_step(client, sample):
    """播放看过的一批一起标成已审：一步撤销全部回到原样；还能人工标记（flag）。"""
    pid, _ = opened(client, sample)
    client.post(f"/api/projects/{pid}/run", json={})
    wait_job(client, pid)
    review = lambda: {c["id"]: c["review"] for c in client.get(f"/api/projects/{pid}/data").json()["cues"]}
    before = review()
    assert client.post(f"/api/projects/{pid}/review", json={"ids": ["q1", "q2"], "review": "ok"}).status_code == 200
    client.post(f"/api/projects/{pid}/review", json={"ids": ["q3"], "review": "flag"})
    after = review()
    assert after["q1"] == after["q2"] == "ok" and after["q3"] == "flag"
    client.post(f"/api/projects/{pid}/edits/undo")
    client.post(f"/api/projects/{pid}/edits/undo")
    assert review() == before
    assert client.post(f"/api/projects/{pid}/review", json={"ids": ["q1"], "review": "maybe"}).status_code == 400


def test_unify_endpoint_one_undo_step_and_keeps_manual_edits(client, sample):
    """已经翻好的项目也能统一译法：改动算一步撤销、改过的标待审校；手动改过译文的不动。"""
    from nyasub.llm import client as llm_client

    pid, _ = opened(client, sample)
    client.post(f"/api/projects/{pid}/run", json={})
    wait_job(client, pid)
    cues = lambda: {c["id"]: c for c in client.get(f"/api/projects/{pid}/data").json()["cues"]}
    first = cues()["q1"]
    # 再插一条一样的原文，手动给一个不一样的译法
    u = client.post(f"/api/projects/{pid}/cues", json={"start": 40.0, "end": 41.0, "orig": first["orig"]["text"]}).json()["cue"]["id"]
    client.patch(f"/api/projects/{pid}/cues/{u}", json={"tr": {"zh-Hans": "手动的译法"}, "review": "ok"})
    before = cues()
    llm_client.LLM._call = lambda self, s, u_, images=None: {"groups": [
        {"g": 1, "same": True, "reason": "同一句", "items": [{"id": "q1", "tr": "统一后 / 深浦町译文"}, {"id": u, "tr": "统一后 / 深浦町译文"}]}]}
    undo_before = client.get(f"/api/projects/{pid}/data").json()["history"]["undo"]
    r = client.post(f"/api/projects/{pid}/unify").json()
    assert r["groups"] == 1 and r["same"] == 1 and r["changed"] == 1
    after = cues()
    assert after[u]["tr"]["zh-Hans"]["text"] == "手动的译法"                         # 手动改过的不动
    assert after["q1"]["tr"]["zh-Hans"]["text"] == "统一后\n深浦町译文" and after["q1"]["review"] == "todo"
    assert after["q1"]["auto_edits"][0]["kind"] == "unify" and after["q1"]["auto_edits"][0]["applied"] is True
    assert r["history"]["undo"] == undo_before + 1                                 # 一步撤销
    client.post(f"/api/projects/{pid}/edits/undo")
    assert {i: c["tr"] for i, c in cues().items()} == {i: c["tr"] for i, c in before.items()}


def test_cue_from_dropped_ocr_keeps_source_linkage_and_retranslate(client, sample):
    """没进融合的画面字右键新建字幕后：_items 保留来源与截图，单条重译也会带上它的来源对照。"""
    from nyasub.core import config as config_mod
    from nyasub.core.pipeline import Options, Run
    from nyasub.core.store import ProjectDir, save_json
    from nyasub.llm import client as llm_client

    pid, _ = opened(client, sample)
    client.post(f"/api/projects/{pid}/run", json={})
    wait_job(client, pid)
    proj = ProjectDir(sample)
    ev = {"id": "o9", "start": 30.0, "end": 33.0, "text": "直してくれたから大丈夫", "rect": [0.31, 0.91, 0.69, 0.98],
          "zone": "bottom", "score": 1.0, "lines": 1, "vertical": False, "crop": "crops/o9.jpg"}
    save_json(proj.stage("ocr_refine.json"), [ev])

    llm_client.LLM._call = lambda self, s, u, images=None: {"alts": [{"orig": "直してくれたから大丈夫", "tr": "帮忙修好了 现在没事了"}]}
    cue = client.post(f"/api/projects/{pid}/sources/o9/cue").json()["cue"]
    assert cue["sources"] == ["o9"]

    cfg, files = config_mod.load(None, proj / "project.toml")
    run = Run(sample, cfg, Options(), files)
    run.load_state()
    cues, *_ = run.render_context()
    items = run._items(cues)
    assert "o9" in items and items["o9"]["crop"] == "crops/o9.jpg" and items["o9"]["rect"] == ev["rect"]

    seen = {}

    def call(self, s, u, images=None):
        seen["user"] = u
        return {"alts": [{"orig": "直してくれたから大丈夫", "tr": "已经帮忙修好了"}]}

    llm_client.LLM._call = call
    r = client.post(f"/api/projects/{pid}/cues/{cue['id']}/retranslate", json={"instruction": "自然一点"}).json()
    assert r["alts"][0]["tr"] == "已经帮忙修好了"
    assert "## 本条的来源" in seen["user"] and "直してくれたから大丈夫" in seen["user"]


def test_batch_delete_fast_path_and_undo(client, sample):
    """批量删除算一步撤销；返回增量 patch（sources_changed=False），annotate 指纹保持 done。"""
    pid, _ = opened(client, sample)
    client.post(f"/api/projects/{pid}/run", json={})
    wait_job(client, pid)
    before = [c["id"] for c in client.get(f"/api/projects/{pid}/data").json()["cues"]]
    assert len(before) >= 3
    targets = before[:2]

    res = client.post(f"/api/projects/{pid}/cues/batch", json={"ids": targets, "fields": {"delete": True}})
    assert res.status_code == 200
    body = res.json()
    patch = body["patch"]
    assert patch["sources_changed"] is False
    assert patch["order"] == before[2:]
    assert [c["id"] for c in client.get(f"/api/projects/{pid}/data").json()["cues"]] == before[2:]

    plan = {p["stage"]: p["status"] for p in client.get(f"/api/projects/{pid}/plan").json()}
    assert plan["annotate"] == "done"

    undo = client.post(f"/api/projects/{pid}/edits/undo").json()
    assert undo["patch"]["sources_changed"] is False
    assert [c["id"] for c in client.get(f"/api/projects/{pid}/data").json()["cues"]] == before
    assert "删除" in undo["changed"]["what"] and "2" in undo["changed"]["what"]


def test_avoid_zones_api_and_undo(client, sample):
    """手动避让区 API：新增、修改、删除、预览生效、撤销恢复。"""
    pid, _ = opened(client, sample)
    client.post(f"/api/projects/{pid}/run", json={})
    wait_job(client, pid)
    cues = client.get(f"/api/projects/{pid}/data").json()["cues"]
    c0 = cues[0]

    # 1. 新增避让区（覆盖右下角）
    r_add = client.post(f"/api/projects/{pid}/avoid-zones", json={
        "start": c0["start"], "end": c0["end"], "rect": [0.65, 0.55, 0.98, 0.98],
    })
    assert r_add.status_code == 200
    body = r_add.json()
    zid = body["zone"]["id"]
    assert zid == "z1" and body["patch"]["sources_changed"] is False
    assert len(body["patch"]["edits"]["avoid_zones"]) == 1
    assert any(b.get("id") == zid and b.get("zone") for b in body["patch"]["hardsub"])

    # 2. 更新避让区时间
    r_upd = client.patch(f"/api/projects/{pid}/avoid-zones/{zid}", json={"end": c0["end"] + 1.0})
    assert r_upd.status_code == 200
    assert r_upd.json()["zone"]["end"] == round(c0["end"] + 1.0, 3)

    # 3. 删除避让区 + 撤销恢复
    r_del = client.delete(f"/api/projects/{pid}/avoid-zones/{zid}")
    assert r_del.status_code == 200
    assert "avoid_zones" not in r_del.json()["patch"]["edits"]

    undo = client.post(f"/api/projects/{pid}/edits/undo").json()
    assert "z1" in undo["changed"]["what"]
    assert len(undo["patch"]["edits"]["avoid_zones"]) == 1
