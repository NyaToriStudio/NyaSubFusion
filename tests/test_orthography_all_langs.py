"""多语言规范字形归正回归测试（zh-Hans / zh-Hant / ja / en / ko / fr 等通用语言）。"""
from nyasub import lang
from nyasub.llm import translate as tr_mod


def test_zh_hans_normalizes_japanese_shinjitai_and_preserves_8105_and_kokuji():
    zh = lang.get("zh-Hans")
    # 1. 日本新字体/扩张新字体/户籍异体字 -> 《通用规范汉字表》及 BMP 标准正字
    assert zh.normalize_orthography("飞騨高山与飛騨牛") == "飞驒高山与飞驒牛"
    assert zh.normalize_orthography("中嶋雫在瀬戸川散歩") == "中岛雫在濑户川散步"
    assert zh.normalize_orthography("渋谷、金沢、黒部峡谷、桜花") == "涩谷、金泽、黑部峡谷、樱花"
    assert zh.normalize_orthography("小瀬正徳、美穂、朝崎郁恵、滝廉太郎") == "小濑正德、美穗、朝崎郁惠、泷廉太郎"
    assert zh.normalize_orthography("山﨑賢人、髙橋、栁田、邉見、横濵、鴎外") == "山崎贤人、高桥、柳田、边见、横滨、鸥外"

    # 2. 康熙部首 (U+2F00) 与兼容汉字 (U+FA19) 与零宽垃圾符归正
    assert zh.normalize_orthography("\u2f00\u200b\ufa19社") == "一神社"

    # 3. 《通用规范汉字表》多义字（乾/徵/藉/覆/浜/瞭）与中日通用日本国字（雫/峠/辻/畑/栃/冴/堺/宍）100% 不误伤
    keep = "乾隆年间 覆盖 慰藉 宫商角徵羽 瞭望 苏州河支流某浜 中岛雫 野麦峠 栃木县 冴羽獠 堺雅人 宍道湖 古畑任三郎 辻本"
    assert zh.normalize_orthography(keep) == keep

    # 4. 渲染出口 display 同样兜底归正历史旧译文中的日式残字
    assert zh.display("飞騨古川。", {}) == "飞驒古川"


def test_zh_hant_normalizes_shinjitai_and_1to1_simplified_and_flags_ambiguous():
    hant = lang.get("zh-Hant")
    # 日本新字体与无歧义纯简体字 -> 标准正体汉字
    assert hant.normalize_orthography("飞騨高山与飛騨牛") == "飛驒高山與飛驒牛"
    assert hant.normalize_orthography("渋谷、金沢、瀬戸川、黒部、小瀬正徳") == "澀谷、金澤、瀨戶川、黑部、小瀨正德"
    # 一对多歧义纯简体字（如“发”可能为 發 或 髮）不盲目单字硬替，交由 leftover 触发大模型按上下文修正
    assert hant.leftover("头发与出发", orig="髪と出発") is True
    assert hant.leftover("頭髮與出發", orig="髪と出発") is False


def test_japanese_normalizes_chinese_simplified_and_nfd_dakuten():
    ja = lang.get("ja")
    # NFD 拆散假名浊点（か + U+3099 -> が）自动 NFC 合并，且纯中文简体字归正为日本标准新字体
    assert ja.normalize_orthography("飛騨の桜と东海道・车・门・涩谷・金泽") == "飛騨の桜と東海道・車・門・渋谷・金沢"
    assert ja.normalize_orthography("か\u3099き\u3099") == "がぎ"
    # 无法一对一归正的多义纯中文简体字（如“发”可能为 発 或 髪）或韩文谚文触发 leftover
    assert ja.leftover("出发", orig="出発") is True
    assert ja.leftover("안녕하세요", orig="こんにちは") is True
    assert ja.leftover("飛騨の冬ごよみ", orig="飛騨の冬ごよみ") is False


def test_english_korean_and_generic_orthography_and_foreign_leftover():
    en = lang.get("en")
    ko = lang.get("ko")
    fr = lang.get("fr")

    # 全角英数转半角 + NFC 组合西文重音与韩文拆散字母
    assert en.normalize_orthography("ＮＨＫ　２０２６ cafe\u0301") == "NHK　2026 café"
    assert ko.normalize_orthography("\u1100\u1161") == "가"

    # 英语、法语、韩语中若残留未译出的汉字或日文假名，leftover 均准确拦截
    assert en.leftover("Welcome to 飛騨高山", orig="飛騨高山へようこそ") is True
    assert en.leftover("Welcome to Hida Takayama", orig="飛騨高山へようこそ") is False
    assert fr.leftover("Bienvenue à 飛騨", orig="飛騨へようこそ") is True
    assert fr.leftover("Bienvenue à Hida", orig="飛騨へようこそ") is False
    assert ko.leftover("히다 飛騨 마을", orig="飛騨の町") is True
    assert ko.leftover("히다 다카야마 마을", orig="飛騨高山の町") is False


def test_glossary_and_cue_translation_pipeline_normalizes_terms():
    zh = lang.get("zh-Hans")
    terms = [
        {"src": "飛騨", "tr": "飞騨", "note": "飞騨地区"},
        {"src": "中嶋 しずく", "tr": "中嶋雫", "note": "飞騨古川居民"},
    ]
    tr_mod.normalize_terms_orthography(terms, zh)
    assert terms[0]["tr"] == "飞驒" and terms[0]["note"] == "飞驒地区"
    assert terms[1]["tr"] == "中岛雫" and terms[1]["note"] == "飞驒古川居民"
