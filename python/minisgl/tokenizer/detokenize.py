# =============================================================================
# 增量 Token 反序列化
# =============================================================================
# 本模块实现用于流式文本生成的增量反序列化。
# 将 token ID 转换回文本，同时处理：
# - 部分字符序列（UTF-8 续传）
# - CJK 字符检测以正确处理间距
# - 流式响应的增量输出
# - 多轮对话的状态管理
# DetokenizeManager 为每个用户维护解码状态以实现高效的流式处理。

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List

if TYPE_CHECKING:
    from transformers import LlamaTokenizer

from minisgl.message import DetokenizeMsg

# 借鉴自 sglang


# 用于正确文本间距的 CJK 字符检测辅助函数
def _is_chinese_char(cp: int):
    """检查 CP 是否是 CJK 字符的码点。"""
    # 这里将"中文字符"定义为 CJK Unicode 块中的任何字符：
    #   https://en.wikipedia.org/wiki/CJK_Unified_Ideographs_(Unicode_block)
    #
    # 注意，CJK Unicode 块并非全部日文和韩文字符，尽管其名称如此。
    # 现代韩文谚文字母是不同的区块，日文平假名和片假名也是。
    # 这些字母用于书写以空格分隔的单词，因此不作特殊处理，
    # 与所有其他语言一样对待。
    if (
        (cp >= 0x4E00 and cp <= 0x9FFF)
        or (cp >= 0x3400 and cp <= 0x4DBF)  #
        or (cp >= 0x20000 and cp <= 0x2A6DF)  #
        or (cp >= 0x2A700 and cp <= 0x2B73F)  #
        or (cp >= 0x2B740 and cp <= 0x2B81F)  #
        or (cp >= 0x2B820 and cp <= 0x2CEAF)  #
        or (cp >= 0xF900 and cp <= 0xFAFF)
        or (cp >= 0x2F800 and cp <= 0x2FA1F)  #
    ):  #
        return True

    return False


def find_printable_text(text: str):
    """返回文本中最长的可打印子串，仅包含完整单词。"""
    # 借鉴自 https://github.com/huggingface/transformers/blob/061580c82c2db1de9139528243e105953793f7a2/src/transformers/generation/streamers.py#L99

    # 在换行符之后，刷新缓存。
    if text.endswith("\n"):
        return text
    # 如果最后一个 token 是 CJK 字符，打印这些字符。
    elif len(text) > 0 and _is_chinese_char(ord(text[-1])):
        return text
    # 否则如果倒数第二个 token 是 CJK 字符，打印除最后一个字符外的所有字符。
    elif len(text) > 1 and _is_chinese_char(ord(text[-2])):
        return text[:-1]
    # 否则，打印到最后一个空格字符（简单的启发式方法，避免打印不完整的单词，
    # # 后续 token 可能会更改——可能有更聪明的做法！）
    else:
        return text[: text.rfind(" ") + 1]


# 用于跟踪单个用户增量解码状态的 dataclass
@dataclass
class DecodeStatus:
    decoded_ids: List[int]
    decoded_str: str
    read_offset: int  # length of read ids
    surr_offset: int  # length of surr ids
    sent_offset: int  # length of sent out string


# 增量 token 反序列化的管理器类
# 维护每个用户的解码状态，处理流式文本生成，
# 正确处理部分序列和 CJK 字符
class DetokenizeManager:
    def __init__(self, tokenizer: LlamaTokenizer) -> None:
        # uid -> DecodeStatus
        self.decode_map: Dict[int, DecodeStatus] = {}
        self.tokenizer = tokenizer

    def detokenize(self, msgs: List[DetokenizeMsg]) -> List[str]:
        read_ids: List[List[int]] = []
        surr_ids: List[List[int]] = []
        for msg in msgs:
            if msg.uid not in self.decode_map:
                self.decode_map[msg.uid] = DecodeStatus(
                    decoded_ids=[],
                    decoded_str="",
                    read_offset=0,
                    surr_offset=0,
                    sent_offset=0,
                )
            s = self.decode_map[msg.uid]
            if not msg.finished:
                s.decoded_ids.append(msg.next_token)
            read_ids.append(s.decoded_ids[s.surr_offset :])
            surr_ids.append(s.decoded_ids[s.surr_offset : s.read_offset])

        read_texts = self.tokenizer.batch_decode(read_ids)
        surr_texts = self.tokenizer.batch_decode(surr_ids)

        incremental_strs: List[str] = []
        for msg, read_str, surr_str in zip(msgs, read_texts, surr_texts, strict=True):
            s = self.decode_map[msg.uid]
            new_text = read_str[len(surr_str) :]
            # 流式分块：更新解码状态
            if len(new_text) > 0 and not new_text.endswith("�"):
                output_str = s.decoded_str + new_text
                s.decoded_str = output_str
                s.surr_offset = s.read_offset
                s.read_offset = len(s.decoded_ids)
            else:
                new_text = find_printable_text(new_text)
                output_str = s.decoded_str + new_text

            incremental_output = output_str[s.sent_offset :]
            s.sent_offset = len(output_str)
            incremental_strs.append(incremental_output)
            if msg.finished:
                del self.decode_map[msg.uid]

        return incremental_strs
