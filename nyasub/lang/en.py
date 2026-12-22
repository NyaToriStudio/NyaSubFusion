import re

from .base import LINE_RULES, LanguagePack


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

    def prompt_target_rules(self, opts: dict) -> str:
        n = int(opts.get("line_chars") or self.line_chars)
        orth = ("用字与专名规范：严格使用标准英语拼写与国际通行官方译名/标准罗马字（如日语地名人名采用标准 Hepburn 罗马字与官方英文名，如 飛騨→Hida、東京→Tokyo），"
                "严禁在英文译文中残留任何汉字、假名或谚文。")
        return f"字幕长度：英语每行不超过 {n} 个字符，每条最多 2 行（行之间用换行符，JSON 里写作 \\n）。" + LINE_RULES + orth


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

    def prompt_target_rules(self, opts: dict) -> str:
        n = int(opts.get("line_chars") or self.line_chars)
        orth = ("用字与专名规范：严格遵循现代韩语标准正字法（한글 맞춤법）与韩国国立国语院外来语表记规范（외래어 표기법，如 飛騨→히다、東京→도쿄），"
                "全部使用规范韩文谚文书写，严禁夹杂汉字或日文假名。")
        return f"字幕长度：韩语每行不超过 {n} 个字符，每条最多 2 行（行之间用换行符，JSON 里写作 \\n）。" + LINE_RULES + orth

