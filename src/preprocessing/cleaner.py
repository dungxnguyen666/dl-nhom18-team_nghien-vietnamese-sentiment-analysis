import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, Optional

try:
    from pyvi import ViTokenizer
except ImportError:
    ViTokenizer = None

_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


def _load_json_dict(filename: str, fallback: Dict[str, str]) -> Dict[str, str]:
    path = _DATA_DIR / filename
    if path.is_file():
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    return fallback


class VietnameseTextCleaner:
    """Tiền xử lý văn bản tiếng Việt: Unicode NFC, bỏ URL/HTML, emoji, teencode, tách từ PyVi.

    Mặc định (`use_json_dicts=True`) nạp từ điển teencode `data/teencode_dict.json` được lọc
    đơn nghĩa (1-to-1) từ bộ ngữ liệu chuẩn hóa ViLexNorm (Nguyen et al., EACL 2024) kết hợp
    giải nhập nhằng miền đại học (`data/build_teencode_dict.py`). Nếu tắt hoặc thiếu file JSON,
    hệ thống lùi về `DEFAULT_TEENCODE_DICT` (35 mục cốt lõi). `keep_punctuation=True` dùng cho
    PhoBERT, False cho TF-IDF và BiLSTM.
    """

    DEFAULT_TEENCODE_DICT: Dict[str, str] = {
        "ko": "không", "k": "không", "khong": "không", "kg": "không", "koff": "không",
        "hong": "không", "hông": "không", "kh": "không", "đc": "được", "dc": "được",
        "ok": "tốt", "okey": "tốt", "oke": "tốt", "okie": "tốt",
        "vs": "với", "j": "gì", "gi": "gì", "z": "vậy", "zậy": "vậy", "v": "vậy",
        "t": "tôi", "ng": "người", "mn": "mọi người",
        "sv": "sinh viên", "gv": "giảng viên", "đk": "đăng ký", "dk": "đăng ký",
        "trc": "trước", "vkl": "rất", "vl": "rất", "thik": "thích", "iu": "yêu",
        "bt": "bình thường", "bth": "bình thường", "ntn": "như thế nào",
    }

    DEFAULT_EMOJI_DICT: Dict[str, str] = {
        ":))": " tích_cực ", "=))": " tích_cực ", ":)": " tích_cực ", "<3": " tích_cực ",
        "colonsmile": " tích_cực ", "colonlovelove": " tích_cực ", "colonhihi": " tích_cực ",
        ":((": " tiêu_cực ", ":(": " tiêu_cực ", "=(": " tiêu_cực ",
        "colonsad": " tiêu_cực ", "coloncontemn": " tiêu_cực ",
        "👍": " tích_cực ", "❤️": " tích_cực ", "😊": " tích_cực ", "😍": " tích_cực ",
        "😢": " tiêu_cực ", "😭": " tiêu_cực ", "😡": " tiêu_cực ", "👎": " tiêu_cực ",
    }

    def __init__(self, teencode_dict=None, emoji_dict=None, use_word_segmentation=True,
                lowercase=True, normalize_teencode=True, normalize_emoji=True,
                keep_punctuation=False, use_json_dicts=True):
        if use_word_segmentation and ViTokenizer is None:
            raise ImportError("Cần cài pyvi (pip install pyvi) hoặc đặt use_word_segmentation=False.")

        if teencode_dict is None:
            tc = _load_json_dict("teencode_dict.json", self.DEFAULT_TEENCODE_DICT) if use_json_dicts else self.DEFAULT_TEENCODE_DICT
        else:
            tc = teencode_dict
        self.teencode_dict = {k.lower(): v for k, v in tc.items()}

        if emoji_dict is None:
            em = _load_json_dict("emoji_dict.json", self.DEFAULT_EMOJI_DICT) if use_json_dicts else self.DEFAULT_EMOJI_DICT
        else:
            em = emoji_dict
        self.emoji_dict = {k: f" {v.strip()} " for k, v in em.items()}
        self._emoji_lookup = {k.lower(): v for k, v in self.emoji_dict.items()}
        keys = sorted(self.emoji_dict, key=len, reverse=True)  # ":))" trước ":)"
        self._emoji_re = (
            re.compile("|".join(map(re.escape, keys)), re.IGNORECASE) if keys else None
        )

        self.use_word_segmentation = use_word_segmentation
        self.lowercase = lowercase
        self.normalize_teencode = normalize_teencode
        self.normalize_emoji = normalize_emoji
        self.keep_punctuation = keep_punctuation

    def normalize_unicode(self, text: str) -> str:
        return unicodedata.normalize("NFC", text)

    def replace_emojis(self, text: str) -> str:
        if self._emoji_re is None:
            return text
        return self._emoji_re.sub(lambda m: self._emoji_lookup[m.group(0).lower()], text)

    def strip_urls_html(self, text: str) -> str:
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)
        return re.sub(r"</?[a-zA-Z][^>]*>", " ", text)

    def replace_teencode(self, text: str) -> str:
        tokens = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
        normalized_tokens = [
            self.teencode_dict.get(tok.lower(), tok) for tok in tokens
        ]
        return " ".join(normalized_tokens)

    def clean_special_characters(self, text: str) -> str:
        if self.keep_punctuation:
            text = re.sub(r"[^\w\s\d_!?,.;:]", " ", text)
        else:
            text = re.sub(r"[^\w\s\d_]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def remove_diacritics(self, text: str) -> str:
        text = unicodedata.normalize("NFD", text)
        text = re.sub(r"[\u0300-\u036f]", "", text)
        text = text.replace("đ", "d").replace("Đ", "D")
        return unicodedata.normalize("NFC", text)

    def word_segment(self, text: str) -> str:
        if self.use_word_segmentation and ViTokenizer is not None:
            return ViTokenizer.tokenize(text)
        return text

    def clean(self, text: str, remove_accents: bool = False) -> str:
        if not isinstance(text, str) or not text.strip():
            return ""

        text = self.normalize_unicode(text)
        text = self.strip_urls_html(text)          # trước emoji & teencode
        if self.normalize_emoji:
            text = self.replace_emojis(text)
        if self.normalize_teencode:
            text = self.replace_teencode(text)
        if self.lowercase:
            text = text.lower()
        text = self.clean_special_characters(text)
        text = self.word_segment(text)
        if remove_accents:                          # sau khi tách từ
            text = self.remove_diacritics(text)

        return re.sub(r"\s+", " ", text).strip()


_KEEP_PUNCT_CLEANER: Optional[VietnameseTextCleaner] = None


def clean_word_keep_punct(text: str) -> str:
    """Tiền xử lý chuẩn cho PhoBERT/ABSA (khớp cột `clean_word_keep_punct`)."""
    global _KEEP_PUNCT_CLEANER
    if _KEEP_PUNCT_CLEANER is None:
        _KEEP_PUNCT_CLEANER = VietnameseTextCleaner(
            lowercase=False, keep_punctuation=True, use_word_segmentation=True
        )
    return _KEEP_PUNCT_CLEANER.clean(text)


if __name__ == "__main__":
    cleaner = VietnameseTextCleaner()
    sample = "Thầy dạy vkl hay, ok! Ko uổng công đk môn học sâu :))"
    print("Gốc:      ", sample)
    print("Đã xử lý: ", cleaner.clean(sample))
    print("Không dấu:", cleaner.clean(sample, remove_accents=True))
