"""画面字跟踪：滚动字幕（跑马灯、片尾字幕）每条单独成句，不和背景里的字拼成一大条。"""
from nyasub.sources import ocr

W, H = 1280, 720
C = {"min_duration": 0.6, "max_gap": 0.75, "persistent_seconds": 45.0}
FPS = 6
CH = 36  # 字宽 / 字高（像素）


def _track(frames):
    """frames: [(t, [(text, rect)])] → 跟踪完的轨迹（和 scan 里的循环一样，只是不截图）。"""
    active, closed, nid = [], [], 1
    for t, dets in frames:
        dets = [{"text": x, "rect": r, "score": 0.95, "vertical": False} for x, r in dets]
        for d, tr in ocr._match(active, dets, t):
            if tr is None:
                active.append(ocr.Track(nid, t, d))
                nid += 1
            else:
                tr.add(t, d)
                n = len(d["text"])
                if n > tr.snap_len:
                    tr.snap_len, tr.snap_rect, tr.snap_t, tr.snapshot = n, d["rect"], t, "x"
        still = []
        for tr in active:
            (still if t - tr.last <= C["max_gap"] else closed).append(tr)
        active = still
    return closed + active


def _crawl(items, speed, y, seconds, also=()):
    """一行字从右往左跑：items 是 [(文字, 起点 x)]，出画面的部分截掉（文字也只剩看得见的那几个字）。"""
    frames = []
    for k in range(int(seconds * FPS)):
        t = k / FPS
        dets = list(also)
        for text, x0 in items:
            x = x0 - speed * t
            lo, hi = max(0.0, x), min(float(W), x + CH * len(text))
            if hi - lo < CH:
                continue
            a, b = int((lo - x) // CH), int(-(-(hi - x) // CH))
            dets.append((text[a:b], (lo, y, hi, y + CH)))
        frames.append((t, dets))
    return frames


def test_crawl_items_tracked_one_event_each():
    items = [("語り柴田祐規子", 1300), ("撮影岡本亮", 1700), ("音声濱口大蔵", 2050), ("制作統括河合明子", 2450)]
    # 背景里一直不动的字（招牌），不能和滚动字幕拼到一起
    sign = ("雪菜の里", (900.0, 560.0, 1040.0, 596.0))
    ev = ocr._build_events(_track(_crawl(items, 300, 600, 14, also=[sign])), C, FPS, W, H, 3600)
    texts = [e["text"] for e in ev]
    for text, _ in items:
        assert texts.count(text) == 1, texts
    assert "雪菜の里" in texts
    moving = [e for e in ev if e.get("moving")]
    assert sorted(e["text"] for e in moving) == sorted(t for t, _ in items)
    assert all("moving" not in e for e in ev if e["text"] == "雪菜の里")


def _roll(lines, speed, seconds):
    """片尾字幕往上滚：lines 是 [(职务, 姓名, 起点 y)]，职务和姓名识别成两个框，中间空一个字。"""
    frames = []
    for k in range(int(seconds * FPS)):
        t = k / FPS
        dets = []
        for role, name, y0 in lines:
            y = y0 - speed * t
            if 0 <= y and y + CH <= H:
                x = 400.0
                dets.append((role, (x, y, x + CH * len(role), y + CH)))
                x += CH * (len(role) + 1)
                dets.append((name, (x, y, x + CH * len(name), y + CH)))
        frames.append((t, dets))
    return frames


def test_roll_role_and_name_joined_line_by_line():
    lines = [("語り", "松たか子", 730), ("撮影", "山田太郎", 730 + 2 * CH), ("音響効果", "高橋次郎", 730 + 4 * CH)]
    ev = ocr._build_events(_track(_roll(lines, 80, 14)), C, FPS, W, H, 3600)
    assert sorted(e["text"] for e in ev) == ["撮影山田太郎", "語り松たか子", "音響効果高橋次郎"]


def test_crawl_pieces_along_motion_kept_apart():
    # 横着走的字：前后两段间隔一个字也不拼（一条条片尾字幕 / 跑马灯的几句话本来就挨着）
    items = [("語り", 1300), ("松たか子", 1300 + 3 * CH), ("撮影", 1300 + 8 * CH)]
    ev = ocr._build_events(_track(_crawl(items, 300, 600, 12)), C, FPS, W, H, 3600)
    assert sorted(e["text"] for e in ev) == ["撮影", "松たか子", "語り"]


def test_two_row_crawl_joins_rows_of_one_credit():
    # 横着走的两行片尾字幕：上行「职务 姓名」、下行第二个人，同一条的上下两行拼成一条
    top = _crawl([("撮影岡本亮", 1300), ("音声濱口大蔵", 1300 + 9 * CH)], 300, 600, 12)
    bottom = _crawl([("水上智重子", 1300 + 2 * CH), ("佐久間敏美", 1300 + 12 * CH)], 300, 642, 12)
    frames = [(t, a + b) for (t, a), (_, b) in zip(top, bottom)]
    ev = ocr._build_events(_track(frames), C, FPS, W, H, 3600)
    assert sorted(e["text"] for e in ev) == ["撮影岡本亮\n水上智重子", "音声濱口大蔵\n佐久間敏美"]


def test_fast_crawl_still_tracked_with_prediction():
    # 每帧移动 60 像素、比一个两字的词还宽一半：只看上一帧的位置跟不上
    ev = ocr._build_events(_track(_crawl([("語り", 1300), ("井上二郎", 1500)], 360, 640, 6)), C, FPS, W, H, 3600)
    assert sorted(e["text"] for e in ev) == ["井上二郎", "語り"]


def test_long_crawl_not_dropped_as_logo():
    # 很慢的跑马灯：一条要在画面上待一分多钟，不能当成台标去掉
    ev = ocr._build_events(_track(_crawl([("きょうの天気は晴れ", 1300)], 18, 650, 80)), C, FPS, W, H, 600)
    assert [e["text"] for e in ev] == ["きょうの天気は晴れ"]


def test_static_lines_still_grouped():
    two = [("北海道", (500.0, 600.0, 608.0, 636.0)), ("積丹町", (500.0, 642.0, 608.0, 678.0))]
    frames = [(k / FPS, two) for k in range(18)]
    ev = ocr._build_events(_track(frames), C, FPS, W, H, 3600)
    assert [e["text"] for e in ev] == ["北海道\n積丹町"]
    assert "moving" not in ev[0]
    assert [p[4] for p in ev[0]["pieces"]] == ["北海道", "積丹町"]  # 每块字各自的框也记下来


def test_tight_rect_keeps_only_caption_lines():
    # 招牌上的字（わに / わにで / かんす）被并进了字幕这条画面字；最终原文里只有字幕两行，框只包这两行
    pieces = [[0.627, 0.686, 0.753, 0.826, "わに"], [0.788, 0.653, 0.905, 0.761, "わにで"],
              [0.221, 0.835, 0.536, 0.91, "(ワニが)ほんと好き"], [0.22, 0.899, 0.781, 0.988, "お正月くらいしか食べられないから"],
              [0.765, 0.89, 0.888, 0.982, "かんす"]]
    text = "わにわにで\n(ワニが)ほんと好き油\nお正月くらいしか食べられないからかんす"
    assert ocr.tight_rect(pieces, text, "（ワニが）ほんと好き　お正月くらいしか食べられないから") == [0.22, 0.835, 0.781, 0.988]
    # 注音小字、漏翻的一行（对齐、紧挨着）画面上照样有，留在框里
    ruby = [[0.3836, 0.7958, 0.457, 0.8417, "そじょう"], [0.2898, 0.8292, 0.7094, 0.9222, "鮭が遡上している時期は"],
            [0.2945, 0.9042, 0.568, 0.9917, "きっとにぎやかで"]]
    assert ocr.tight_rect(ruby, "そじょう\n鮭が遡上している時期は\nきっとにぎやかで", "鮭が遡上している時期は　きっとにぎやかで")[1] == 0.7958
    lines = [[0.2469, 0.7986, 0.7531, 0.9069, "(1キロ)4,000円とか5,000円"], [0.2523, 0.8944, 0.6047, 0.9931, "120万円くらいの儲け"]]
    assert ocr.tight_rect(lines, "(1キロ)4,000円とか5,000円\n120万円くらいの儲け", "（１キロ）4,000円とか5,000円")[3] == 0.9931
    # 重新检测漏了真字幕的一行：凑不齐，不收紧
    assert ocr.tight_rect(pieces[2:3], text, "（ワニが）ほんと好き　お正月くらいしか食べられないから") is None


# ---------------- 同一处换成另一句 ----------------
# 两句结尾一样（「即いいって言ってくれたんで」→「応援するって言ってくれたんで」）也要拆成两条，各有自己的时间和截图；
# 渐入时的半截、认错一两帧、一直认错一个字都不拆；拆开后发现其实是同一句（认错了一阵）再并回去。

LINE_RECT = (500.0, 960.0, 1400.0, 1050.0)


def _lines_run(texts, fps=3.0, need=2):
    """按顺序每帧认出一句（None = 这一帧没认出字），返回轨迹。截图路径记成“帧号”，看截图取自哪一帧。"""
    active, nid = [], 1
    for i, txt in enumerate(texts):
        dets = [] if txt is None else [{"rect": LINE_RECT, "text": txt, "score": 0.99, "vertical": False}]
        nid = ocr._step(active, dets, i / fps, nid, need, lambda i=i: f"f{i}")
    return ocr._rejoin(active)


def _lines(tracks):
    return [(t.best_text(), round(t.first, 2), round(t.last, 2)) for t in tracks]


A = "即 いいって言ってくれたんで"
B = "応援するって言ってくれたんで"


def test_two_lines_same_place_are_split():
    tracks = _lines_run([A] * 6 + [B] * 6)
    assert _lines(tracks) == [(A, 0.0, 1.67), (B, 2.0, 3.67)]
    a, b = tracks
    assert int(a.snapshot[1:]) < 6 <= int(b.snapshot[1:])   # 各用自己那句的截图
    assert a.snap_t < 2.0 <= b.snap_t


def test_split_needs_the_new_line_to_stay():
    # 换上来的另一句只出现一帧就没了（闪一下 / 认错）：不拆
    assert _lines(_lines_run([A] * 5 + [B] + [A] * 5)) == [(A, 0.0, 3.33)]
    # 每秒 10 帧时要稳定半秒（5 帧）才拆
    assert len(_lines_run([A] * 10 + [B] * 4 + [A] * 3, fps=10, need=5)) == 1
    assert len(_lines_run([A] * 10 + [B] * 6, fps=10, need=5)) == 2


def test_fade_in_and_misreads_stay_one_line():
    fade = ["応援", "応援する", "応援するって言", B, B, B, B]
    assert _lines(_lines_run(fade)) == [(B, 0.0, 2.0)]
    typo = B[:-1] + "て"   # 一直认错一个字
    assert len(_lines_run([B, typo, typo, B, typo, typo, typo])) == 1


def test_misread_for_a_while_is_joined_back():
    """动画标题有半秒多都认成了别的字，后来又认对了：拆开的两条最后认定的字一样，并回一条。"""
    title, wrong = "サヨナラまでの日々", "サヨナうまでのロ々"
    assert _lines(_lines_run([title] * 4 + [wrong] * 3 + [title] * 6)) == [(title, 0.0, 4.0)]


def test_words_added_in_front_after_a_while_is_another_line():
    """「寒いです」显示了一阵，接着同一处换成「めちゃめちゃ寒いです」（又说了一句）：拆成两条。
    开头几个字只有一两帧没认出来（「ちゃ寒いです」）的不拆。"""
    short, full = "寒いです", "めちゃめちゃ寒いです"
    assert _lines(_lines_run([short] * 6 + [full] * 6, fps=10, need=5)) == [(short, 0.0, 0.5), (full, 0.6, 1.1)]
    assert len(_lines_run(["ちゃ寒いです"] * 2 + [full] * 8, fps=10, need=5)) == 1
    # 从前往后逐字出现（半截是开头）照旧是一条，哪怕半截停了一阵
    assert len(_lines_run(["めちゃめちゃ"] * 6 + [full] * 6, fps=10, need=5)) == 1


def test_sustained_single_char_replacement_splits_but_flicker_does_not():
    """同位置只有一字之差的稳定切换（连续日期、上午/下午等）拆成独立条目；单帧错字、低置信抖动和逐字淡入不拆。"""
    assert [t.best_text() for t in _lines_run(["7月15日"] * 10 + ["7月16日"] * 10 + ["7月17日"] * 10, fps=10, need=5)] == [
        "7月15日", "7月16日", "7月17日"]
    assert [t.best_text() for t in _lines_run(["午前"] * 10 + ["午後"] * 10, fps=10, need=5)] == ["午前", "午後"]
    assert len(_lines_run(["7月15日"] * 10 + ["7月1S日"] + ["7月15日"] * 10, fps=10, need=5)) == 1
    assert len(_lines_run(["追憶の"] * 10 + ["追憶のアジサイ"] * 10, fps=10, need=5)) == 1
    # 置信度不高（< SHORT_SCORE）：哪怕连续出现也不按一字之差拆分
    active, nid = [], 1
    for i, (txt, sc) in enumerate([("7月15日", 0.99)] * 10 + [("7月1S日", 0.75)] * 8):
        nid = ocr._step(active, [{"rect": LINE_RECT, "text": txt, "score": sc, "vertical": False}],
                        i / 10.0, nid, 5, lambda i=i: f"f{i}")
    assert len(ocr._rejoin(active)) == 1


def test_faithful_static_split_short_qa_and_punct_only():
    """静态轨迹一字变短（「大丈夫か？」→「大丈夫」）或仅句末语气标点切换（「本当？」→「本当」）忠实拆分，且不误并回。"""
    # 1) #314/#315 问句后紧接同位单字变短应答
    qa = _lines_run(["大丈夫か？"] * 10 + ["大丈夫"] * 10, fps=10, need=5)
    assert [t.best_text() for t in qa] == ["大丈夫か？", "大丈夫"]
    assert round(qa[0].last, 2) == 0.9 and round(qa[1].first, 2) == 1.0

    # 2) 仅句末问号/感叹号切换（「本当？」→「本当」），_rejoin 不会误并回一条
    pq = _lines_run(["本当？"] * 10 + ["本当"] * 10, fps=10, need=5)
    assert [t.best_text() for t in pq] == ["本当？", "本当"]

    # 3) 仅闪现 1~2 帧标点抖动不拆
    assert len(_lines_run(["本当？"] * 10 + ["本当"] * 2 + ["本当？"] * 8, fps=10, need=5)) == 1

    # 4) 左边缘锚定正向逐字渐显（「大丈夫」停顿后扩成「大丈夫ですよ」）仍豁免不拆
    assert len(_lines_run(["大丈夫"] * 10 + ["大丈夫ですよ"] * 10, fps=10, need=5)) == 1


def test_moving_text_box_leaves_out_pieces_already_off_screen():
    """镜头扫过酒单：截图那一刻已经移出画面的块被夹在画面边上（[0, 1, 0, 1]），框不能因此撑到画面底下；字照旧留着。"""
    e = {"moving": True, "vertical": False, "text": "①七贤\n⑨神開", "rect": [0.0, 0.12, 0.98, 1.0],
         "crop_rect": [0.0, 0.12, 0.98, 1.0], "snap_rect": [0.0, 0.12, 0.98, 1.0], "zone": "middle",
         "pieces": [[0.70, 0.12, 0.74, 0.16, "①七贤"], [0.06, 0.50, 0.98, 0.65, "③八海山"], [0.0, 1.0, 0.0, 1.0, "⑨神開"]]}
    ocr.drop_offscreen(e)
    assert e["rect"] == e["crop_rect"] == e["snap_rect"] == [0.06, 0.12, 0.98, 0.65]
    assert len(e["pieces"]) == 2 and e["text"] == "①七贤\n⑨神開"
    still = {"vertical": False, "rect": [0.0, 0.5, 0.1, 1.0], "pieces": [[0.0, 1.0, 0.0, 1.0, "x"], [0.0, 0.5, 0.1, 0.6, "y"]]}
    assert ocr.drop_offscreen(dict(still))["rect"] == still["rect"]  # 不是移动的字：不动


def test_short_clean_caption_is_kept():
    """只出现 0.6 秒的采访字幕（10 帧/秒扫到 6 帧，算出来 0.5999…）：每帧都认出、置信度高，要留下；一两个字闪一下的照旧丢。"""
    fps = 10
    cap = [(1580.0 + k / fps, [("すごくありがたい", (400, 640, 900, 680))]) for k in range(6)]
    flash = [(1590.0 + k / fps, [("口", (100, 100, 130, 130))]) for k in range(4)]
    ev = ocr._build_events(_track(cap + flash), C, fps, W, H, 3600)
    assert [e["text"] for e in ev] == ["すごくありがたい"]
    assert round(ev[0]["end"] - ev[0]["start"], 2) == 0.6


def test_box_change_rechecks_static_frame():
    """画面整体没变（缩略图看不出），但上一次认出字的框里变了（小字在不动的画面上淡出）：要重新识别。"""
    import numpy as np

    prev = np.full((720, 1280), 120, np.uint8)
    prev[690:710, 30:400] = 250  # 左下角的小字
    gone = np.full((720, 1280), 120, np.uint8)
    dets = [{"rect": (30, 690, 400, 710)}]
    assert ocr._boxes_changed(gone, prev, dets, (0, 0, 1280, 720))
    assert not ocr._boxes_changed(prev.copy(), prev, dets, (0, 0, 1280, 720))


def test_resolve_workers(monkeypatch):
    monkeypatch.setattr(ocr, "resolve", lambda c: dict(c, use_cuda=False))
    monkeypatch.setattr("os.cpu_count", lambda: 10)
    assert ocr.resolve_workers({"workers": 0}) == (4, 2)
    assert ocr.resolve_workers({"workers": 1}) == (1, -1)
    assert ocr.resolve_workers({"workers": 6}) == (6, 1)
    assert ocr.resolve_workers({"workers": 2, "intra_threads": 4}) == (2, 4)
    assert ocr.resolve_workers({"workers": 1, "intra_threads": 2}) == (1, 2)

    monkeypatch.setattr("os.cpu_count", lambda: 2)
    assert ocr.resolve_workers({"workers": 0}) == (1, -1)

    monkeypatch.setattr(ocr, "resolve", lambda c: dict(c, use_cuda=True))
    assert ocr.resolve_workers({"workers": 0}) == (1, -1)
    assert ocr.resolve_workers({"workers": 3}) == (3, -1)


def test_scan_parallel_matches_serial(monkeypatch, tmp_path):
    """并行扫描（含静态帧跳过和框内局部变化）与串行扫描输出完全一致。"""
    import numpy as np
    from nyasub.core.config import OcrCfg
    from nyasub.sources import media

    W, H = 320, 180
    # 构造 12 帧：前 4 帧背景渐变（触发 OCR），中间 4 帧完全静止，后 4 帧仅文字框内变亮（触发 _boxes_changed）
    frames = []
    for i in range(12):
        t = round(i * 0.5, 2)
        if i < 4:
            img = np.full((H, W, 3), 20 + i * 15, dtype=np.uint8)
        elif i < 8:
            img = frames[3][1].copy()
        else:
            img = frames[3][1].copy()
            img[120:150, 40:260] = 240  # 仅字幕区域变化（面积 < 0.5% 不会触发全帧 thumb 差分）
        frames.append((t, img))

    def fake_iter_frames(*args, **kwargs):
        for t, img in frames:
            yield t, img.copy()

    class FakeEng:
        def __init__(self):
            self.unread = []

    def fake_detect(eng, img, min_score):
        bright = int(img[135, 150, 0]) > 200
        eng.unread = []
        return [{
            "rect": (40.0, 120.0, 260.0, 150.0),
            "text": "新しい字幕" if bright else "最初の字幕",
            "score": 0.99,
            "vertical": False,
        }]

    monkeypatch.setattr(media, "iter_frames", fake_iter_frames)
    monkeypatch.setattr(media, "frame_size", lambda vinfo, h: (W, H))
    monkeypatch.setattr(ocr, "make_engine", lambda *a, **kw: FakeEng())
    monkeypatch.setattr(ocr, "_detect", fake_detect)
    monkeypatch.setattr(ocr, "resolve", lambda c: dict(c, use_cuda=False, det_model="small", rec_model="small"))

    info = {"duration": 120.0, "start_time": 0.0, "video": {"width": W, "height": H, "aspect": W / H}}
    cfg_serial = OcrCfg(fps=2.0, height=H, workers=1, skip_static=True).model_dump()
    cfg_par = OcrCfg(fps=2.0, height=H, workers=4, skip_static=True).model_dump()

    ev_serial = ocr.scan("dummy.mp4", info, cfg_serial, str(tmp_path / "s"), "japan")
    ev_par = ocr.scan("dummy.mp4", info, cfg_par, str(tmp_path / "p"), "japan")

    assert len(ev_serial) == len(ev_par) >= 2
    for a, b in zip(ev_serial, ev_par):
        assert a["text"] == b["text"]
        assert a["start"] == b["start"]
        assert a["end"] == b["end"]
        assert a["rect"] == b["rect"]


def test_alternating_captions_not_bridged_by_background_sign():
    """画面底部先后交替出现的两句字幕，即使边缘挨着右侧长时间停留的背景板，也不能通过背景板被合并成同一条。"""
    board_top = ("ありのままの良浜は", (1021.0, 526.0, 1136.0, 591.0))
    board_bot = ("また会おうね", (1027.0, 596.0, 1135.0, 652.0))
    line1 = ("本日みなさまにお話をさせていただくのは", (214.0, 652.0, 1071.0, 707.0))
    line2 = ("元ジャイアントパンダ飼育スタッフの吉田です", (176.0, 648.0, 1104.0, 710.0))
    line3 = ("よろしくお願いいたします", (374.0, 651.0, 902.0, 708.0))

    frames = []
    for k in range(60):  # 10 秒（6 fps）
        t = k / FPS
        dets = [board_top, board_bot]
        if k < 18:
            dets.append(line1)
        elif k < 36:
            dets.append(line2)
        elif k < 54:
            dets.append(line3)
        frames.append((t, dets))

    ev = ocr._build_events(_track(frames), C, FPS, W, H, 3600)
    texts = [e["text"] for e in ev]
    assert line1[0] in texts
    assert line2[0] in texts
    assert line3[0] in texts
    # 背景板单独成组，三句字幕各自独立且时间互不吞并
    for line in (line1[0], line2[0], line3[0]):
        e = next(x for x in ev if x["text"] == line)
        assert e["end"] - e["start"] < 4.0

    # 即使背景板只持续 4 秒（跟第一句刚好重合 2.5s >= 60%），也不能把前后不重合的第二句传递并进来
    short_frames = []
    for k in range(24):  # 4 秒
        t = k / FPS
        dets = [board_bot]
        dets.append(line1 if k < 15 else line2)
        short_frames.append((t, dets))
    ev2 = ocr._build_events(_track(short_frames), C, FPS, W, H, 3600)
    assert any(line1[0] in e["text"] and line2[0] not in e["text"] for e in ev2)
    assert any(line2[0] in e["text"] and line1[0] not in e["text"] for e in ev2)


def test_atomic_static_tracks_and_group_static_fallback():
    """group_static=False 时静态字保留单行原子轨迹（供整帧 VLM 分组）；不走 VLM 时调用 group_static 可等价合并。"""
    two = [("北海道", (500.0, 600.0, 608.0, 636.0)), ("積丹町", (500.0, 642.0, 608.0, 678.0))]
    frames = [(k / FPS, two) for k in range(18)]
    atomic = ocr._build_events(_track(frames), C, FPS, W, H, 3600, group_static=False)
    assert [e["text"] for e in atomic] == ["北海道", "積丹町"]
    grouped = ocr.group_static(atomic, aspect=W / H)
    assert [e["text"] for e in grouped] == ["北海道\n積丹町"]
    assert [p[4] for p in grouped[0]["pieces"]] == ["北海道", "積丹町"]

    # 滚动字幕即使 group_static=False 仍按同速合并
    lines = [("語り", "松たか子", 730), ("撮影", "山田太郎", 730 + 2 * CH)]
    ev_roll = ocr._build_events(_track(_roll(lines, 80, 14)), C, FPS, W, H, 3600, group_static=False)
    assert sorted(e["text"] for e in ev_roll) == ["撮影山田太郎", "語り松たか子"]


def test_make_engine_sets_safe_cuda_ep_options(monkeypatch):
    """CUDA 引擎必须显式覆盖 RapidOCR 的 EXHAUSTIVE 与 kNextPowerOfTwo 默认项，防止 cuDNN 9 卡死或 CUDNN_FE 报错。"""
    import rapidocr
    from nyasub.core.config import OcrCfg

    captured = []

    class DummyRapidOCR:
        def __init__(self, params=None):
            captured.append(dict(params or {}))

        def build_final_output(self, *a, **k):
            return None

    monkeypatch.setattr(rapidocr, "RapidOCR", DummyRapidOCR)
    monkeypatch.setattr(ocr, "resolve", lambda c: dict(c, use_cuda=True, det_model="medium", rec_model="medium"))

    cfg = OcrCfg(use_cuda=True).model_dump()
    ocr.make_engine(cfg, "japan", quiet=True)
    ocr.make_engine(cfg, "japan", quiet=True, cuda_algo="DEFAULT")

    assert captured[0]["EngineConfig.onnxruntime.use_cuda"] is True
    assert captured[0]["EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search"] == "HEURISTIC"
    assert captured[0]["EngineConfig.onnxruntime.cuda_ep_cfg.arena_extend_strategy"] == "kSameAsRequested"
    assert captured[1]["EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search"] == "DEFAULT"


def test_keep_raw_has_no_reference_cycle():
    """_keep_raw 包装 build_final_output 时不能形成 eng -> build -> eng 引用环，否则失败重试时会泄漏 CUDA 显存。"""
    import gc
    import weakref

    class DummyEng:
        def build_final_output(self, ori_img, det_res, cls_res, rec_res, cropped, op_record):
            return "ok"

    gc.collect()
    gc.disable()
    try:
        eng = DummyEng()
        ocr._keep_raw(eng)
        ref = weakref.ref(eng)
        assert ref() is eng
        del eng
        assert ref() is None
    finally:
        gc.enable()


def test_scan_cuda_warmup_fallback_and_mid_scan_recovery(monkeypatch, tmp_path):
    """复现 CUDNN_FE failure 11：
    1) HEURISTIC 预热报错时自动改用 DEFAULT 重试并成功；
    2) HEURISTIC 与 DEFAULT 均报 CUDNN_FE 时自动切回 CPU 完成扫描；
    3) CUDA 会话静默退化为 CPUExecutionProvider 时被立即识别并切换 CPU 轻量模型；
    4) 扫描途中突发 CUDNN_FE 错误时自动降级重试当前帧，不丢帧、不崩、退出时立即关闭 frame_iter。"""
    import numpy as np
    from nyasub.core.config import OcrCfg
    from nyasub.sources import media

    W, H = 320, 180
    frames = [(round(i * 0.5, 2), np.full((H, W, 3), 20 + i * 20, dtype=np.uint8)) for i in range(4)]
    info = {"duration": 10.0, "start_time": 0.0, "video": {"width": W, "height": H, "aspect": W / H}}
    cfg = OcrCfg(fps=2.0, height=H, workers=0, use_cuda=True, skip_static=False).model_dump()
    cudnn_err = RuntimeError(
        "onnxruntime.capi.onnxruntime_pybind11_state.Fail: [ONNXRuntimeError] : 1 : FAIL : "
        "Non-zero status code returned while running Conv node. Name:'Conv.58' "
        "Status Message: CUDNN_FE failure 11: CUDNN_BACKEND_API_FAILED"
    )

    class FakeSess:
        def __init__(self, provs):
            self._provs = provs

        def get_providers(self):
            return list(self._provs)

    class FakeEng:
        def __init__(self, use_cuda, algo, provs, fail_on=None):
            self.cfg = {}
            self.use_cuda = use_cuda
            self.algo = algo
            self.unread = []
            self.calls = 0
            self._fail_on = fail_on
            self.text_det = type("D", (), {"session": type("W", (), {"session": FakeSess(provs)})()})()

        def __call__(self, img):
            self.calls += 1
            if self._fail_on and self._fail_on(self):
                raise cudnn_err
            return type("R", (), {
                "boxes": [np.array([[20, 100], [200, 100], [200, 130], [20, 130]], dtype=np.float32)],
                "txts": ["テスト字幕"],
                "scores": [0.98],
            })()

    monkeypatch.setattr(media, "frame_size", lambda vinfo, h: (W, H))
    monkeypatch.setattr(ocr, "resolve", lambda c: dict(
        c,
        use_cuda=bool(c.get("use_cuda")),
        det_model="medium" if c.get("use_cuda") else "small",
        rec_model="medium" if c.get("use_cuda") else "small",
    ))

    # 1) HEURISTIC 预热失败 -> DEFAULT 成功
    made = []

    def make_1(c, ocr_lang="japan", threads=-1, quiet=False, cuda_algo="HEURISTIC"):
        uc = bool(c.get("use_cuda"))
        made.append((uc, cuda_algo if uc else "CPU"))
        return FakeEng(uc, cuda_algo, ["CUDAExecutionProvider"], fail_on=(lambda e: e.use_cuda and e.algo == "HEURISTIC"))

    monkeypatch.setattr(ocr, "make_engine", make_1)
    monkeypatch.setattr(media, "iter_frames", lambda *a, **k: ((t, img.copy()) for t, img in frames))
    ev1 = ocr.scan("dummy.ts", info, cfg, str(tmp_path / "case1"), "japan")
    assert made == [(True, "HEURISTIC"), (True, "DEFAULT")]
    assert len(ev1) == 1 and ev1[0]["text"] == "テスト字幕"

    # 2) HEURISTIC 和 DEFAULT 均失败 -> 自动切换 CPU 完成扫描
    made.clear()

    def make_2(c, ocr_lang="japan", threads=-1, quiet=False, cuda_algo="HEURISTIC"):
        uc = bool(c.get("use_cuda"))
        made.append((uc, cuda_algo if uc else "CPU"))
        return FakeEng(uc, cuda_algo, ["CUDAExecutionProvider"] if uc else ["CPUExecutionProvider"], fail_on=(lambda e: e.use_cuda))

    monkeypatch.setattr(ocr, "make_engine", make_2)
    monkeypatch.setattr("os.cpu_count", lambda: 4)
    ev2 = ocr.scan("dummy.ts", info, cfg, str(tmp_path / "case2"), "japan")
    assert made[:2] == [(True, "HEURISTIC"), (True, "DEFAULT")]
    assert all(m == (False, "CPU") for m in made[2:]) and len(made) >= 3
    assert len(ev2) == 1 and ev2[0]["text"] == "テスト字幕"

    # 3) CUDA 静默退化为 CPUExecutionProvider -> 立即切换 CPU 轻量模型
    made.clear()

    def make_3(c, ocr_lang="japan", threads=-1, quiet=False, cuda_algo="HEURISTIC"):
        uc = bool(c.get("use_cuda"))
        made.append((uc, cuda_algo if uc else "CPU"))
        return FakeEng(uc, cuda_algo, ["CPUExecutionProvider"])

    monkeypatch.setattr(ocr, "make_engine", make_3)
    ev3 = ocr.scan("dummy.ts", info, cfg, str(tmp_path / "case3"), "japan")
    assert made[0] == (True, "HEURISTIC") and all(m == (False, "CPU") for m in made[1:])
    assert len(ev3) == 1

    # 4) 扫描途中第 2 帧突发 CUDNN_FE -> 切到 DEFAULT 并重试当前帧，不丢帧
    made.clear()

    def make_4(c, ocr_lang="japan", threads=-1, quiet=False, cuda_algo="HEURISTIC"):
        uc = bool(c.get("use_cuda"))
        made.append((uc, cuda_algo if uc else "CPU"))
        # call 1 = 预热，call 2 = 第 1 帧，call 3 = 第 2 帧触发失败
        return FakeEng(uc, cuda_algo, ["CUDAExecutionProvider"], fail_on=(lambda e: e.use_cuda and e.algo == "HEURISTIC" and e.calls >= 3))

    monkeypatch.setattr(ocr, "make_engine", make_4)
    ev4 = ocr.scan("dummy.ts", info, cfg, str(tmp_path / "case4"), "japan")
    assert made == [(True, "HEURISTIC"), (True, "DEFAULT")]
    assert len(ev4) == 1 and ev4[0]["text"] == "テスト字幕"

    # 5) 中途异常时必须立即关闭 frame_iter（释放底层 ffmpeg 子进程）
    closed_flag = {"closed": False}

    def tracked_iter(*a, **k):
        try:
            for t, img in frames:
                yield t, img.copy()
        finally:
            closed_flag["closed"] = True

    def make_boom(c, ocr_lang="japan", threads=-1, quiet=False, cuda_algo="HEURISTIC"):
        def _boom(e):
            if e.calls >= 2:
                raise ValueError("non-cuda boom")
            return False

        return FakeEng(False, "CPU", ["CPUExecutionProvider"], fail_on=_boom)

    monkeypatch.setattr(ocr, "make_engine", make_boom)
    monkeypatch.setattr(media, "iter_frames", tracked_iter)
    cpu_cfg = dict(cfg, use_cuda=False, workers=1)
    try:
        ocr.scan("dummy.ts", info, cpu_cfg, str(tmp_path / "case5"), "japan")
        assert False, "expected ValueError"
    except ValueError:
        pass
    assert closed_flag["closed"] is True


def test_scan_splits_same_badge_across_empty_wipe_or_cut_without_breaking_same_shot_flicker(monkeypatch, tmp_path):
    """跨空镜头（转场黑条/切镜 0.6s 无字）同模板位置的『水』『BS4K』在 10fps 与 3fps 下均必须拆为两段独立轨迹；
    而同一镜头内偶发漏认 1~2 帧（或 10fps 下单帧闪光）仍保持不断轨。"""
    import numpy as np
    from nyasub.core.config import OcrCfg
    from nyasub.sources import media

    W, H = 320, 180
    info = {"duration": 120.0, "start_time": 0.0, "video": {"width": W, "height": H, "aspect": W / H}}

    class FakeEng:
        def __init__(self):
            self.unread = []
            self.raw_rects = []

    monkeypatch.setattr(media, "frame_size", lambda vinfo, h: (W, H))
    monkeypatch.setattr(ocr, "make_engine", lambda *a, **kw: FakeEng())
    monkeypatch.setattr(ocr, "resolve", lambda c: dict(c, use_cuda=False, det_model="small", rec_model="small"))

    # 1) 10fps：0.0..1.0s 第一段『水』（背景灰 40），1.1..1.5s 转场空画面（背景灰 150，共 0.6s 间隔），1.6..2.6s 第二段『水』（背景灰 190）；
    #    同时在 0.5s 插入 1 帧单帧闪白漏检（250），验证第一段不会因单帧闪白被误拆
    seq_10 = []
    for i in range(27):
        t = round(i * 0.1, 2)
        if i == 5:
            val, has_txt = 250, False  # 单帧闪白漏检
        elif i <= 10:
            val, has_txt = 40, True
        elif i <= 15:
            val, has_txt = 150, False  # 0.6s 转场空镜头
        else:
            val, has_txt = 190, True
        img = np.full((H, W, 3), val, dtype=np.uint8)
        if has_txt:
            img[140:170, 20:60] = 255
        seq_10.append((t, img))

    def detect_badge(eng, img, min_score):
        has = int(img[155, 40, 0]) == 255
        dets = [{"rect": (20.0, 140.0, 60.0, 170.0), "text": "水", "score": 0.99, "vertical": False}] if has else []
        eng.unread = []
        eng.raw_rects = [d["rect"] for d in dets]
        return dets

    monkeypatch.setattr(ocr, "_detect", detect_badge)
    monkeypatch.setattr(media, "iter_frames", lambda *a, **k: ((t, im.copy()) for t, im in seq_10))
    cfg_10 = OcrCfg(fps=10.0, height=H, workers=1, use_cuda=False, skip_static=True).model_dump()
    ev_10 = ocr.scan("dummy.ts", info, cfg_10, str(tmp_path / "fps10"), "japan")
    assert len(ev_10) == 2
    assert ev_10[0]["end"] <= 1.1 and ev_10[1]["start"] >= 1.5

    # 2) 3fps：0.0, 0.33, 0.67 第一段『BS4K』；1.00 切镜空画面（间隔 0.66s <= max_gap 0.75s）；1.33, 1.67, 2.00 第二段『BS4K』
    seq_3 = []
    for i in range(7):
        t = round(i / 3.0, 3)
        if i <= 2:
            val, has_txt = 35, True
        elif i == 3:
            val, has_txt = 160, False  # 切镜且无任何文字轮廓
        else:
            val, has_txt = 165, True
        img = np.full((H, W, 3), val, dtype=np.uint8)
        if has_txt:
            img[140:170, 20:90] = 255
        seq_3.append((t, img))

    monkeypatch.setattr(media, "iter_frames", lambda *a, **k: ((t, im.copy()) for t, im in seq_3))
    cfg_3 = OcrCfg(fps=3.0, height=H, workers=1, use_cuda=False, skip_static=True).model_dump()
    ev_3 = ocr.scan("dummy.ts", info, cfg_3, str(tmp_path / "fps3"), "japan")
    assert len(ev_3) == 2
    assert ev_3[0]["end"] < 1.0 and ev_3[1]["start"] > 1.1
