import re

from .base import LINE_RULES, LanguagePack


_EN_FUNC = frozenset({
    "a", "an", "the", "from", "to", "in", "at", "of", "on", "for", "by", "with", "about", "into", "onto",
    "is", "am", "are", "was", "were", "be", "been", "being", "do", "does", "did",
    "and", "or", "but", "so", "oh", "ah", "um", "uh", "well", "yeah", "yes",
})
_KO_PARTICLES = ("에서", "부터", "까지", "에게", "한테", "으로", "이라", "라고", "은", "는", "이", "가", "을", "를", "도", "만", "에", "로", "와", "과", "요")


class English(LanguagePack):
    code = "en"
    name = "英语"
    whisper = "en"
    ocr_lang = "en"
    line_chars = 42
    cps = 17
    word_based = True
    hallucinations = ("Thanks for watching", "Please subscribe", "Subtitles by")
    meaningful = re.compile(r"[A-Za-z]{2,}")
    foreign = re.compile(r"[ぁ-ゖァ-ヺ㐀-鿿가-힣]")

    def content_key(self, text: str) -> str:
        all_w = [p for _, _, _, p, _ in self.phonetic_tokens(text) if p]
        kept = [w for w in all_w if w not in _EN_FUNC]
        return " ".join(kept or all_w)

    def prompt_lexicon_rules(self) -> str:
        return ("用词与专名规范：严格使用标准英语拼写、地道母语影视/纪录片词汇与国际通行官方英文译名/标准罗马字"
                "（如日语地名人名采用官方英文名或标准 Hepburn 罗马字：飛騨→Hida、新潟→Niigata、東京→Tokyo、人間国宝→Living National Treasure），"
                "避免生硬直译（calque），严禁在英文译文中残留任何汉字、假名或谚文。")

    def prompt_target_rules(self, opts: dict) -> str:
        n = int(opts.get("line_chars") or self.line_chars)
        return f"字幕长度：英语每行不超过 {n} 个字符，每条最多 2 行（行之间用换行符，JSON 里写作 \\n）。" + LINE_RULES + self.prompt_lexicon_rules()


class Korean(LanguagePack):
    code = "ko"
    name = "韩语"
    whisper = "ko"
    ocr_lang = "korean"
    line_chars = 20
    cps = 10
    word_based = True
    meaningful = re.compile(r"[가-힣]")
    foreign = re.compile(r"[ぁ-ゖァ-ヺ㐀-鿿]")

    def content_key(self, text: str) -> str:
        from ..textutil import norm

        words = [re.sub(r"[^\w가-힣]", "", w) for w in (text or "").split()]
        stems = []
        for w in words:
            if not w:
                continue
            for sfx in _KO_PARTICLES:
                if len(w) > len(sfx) and w.endswith(sfx):
                    w = w[:-len(sfx)]
                    break
            nw = norm(w)
            if nw:
                stems.append(nw)
        return "".join(stems) or self.phonetic_norm(text)

    def prompt_lexicon_rules(self) -> str:
        return ("用词与专名规范：严格遵循现代韩语标准正字法（한글 맞춤법）与韩国国立国语院外来语表记规范"
                "（외래어 표기법，如 飛騨→히다、新潟→니가타、東京→도쿄），使用自然地道的现代韩语词汇与恰当敬语阶，严禁夹杂汉字、日文假名或生搬直译词。")

    def prompt_target_rules(self, opts: dict) -> str:
        n = int(opts.get("line_chars") or self.line_chars)
        return f"字幕长度：韩语每行不超过 {n} 个字符，每条最多 2 行（行之间用换行符，JSON 里写作 \\n）。" + LINE_RULES + self.prompt_lexicon_rules()

