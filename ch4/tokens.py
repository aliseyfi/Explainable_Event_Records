"""Token counting for the article prefix and the 256-token block cap.

Chapter 3 counts block length in the summarizer's tokenizer. Pass --tokenizer hf:<name>
(e.g. hf:meta-llama/Llama-3.1-8B-Instruct) to use a Hugging Face tokenizer; the default
is an approximation that is fine for tests but not for the real run.
"""
import re

_WORD = re.compile(r"\w+|[^\w\s]")


class Counter:
    def __init__(self, spec="approx"):
        self.spec = spec
        self._tok = None
        if spec.startswith("hf:"):
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(spec[3:])

    def count(self, text):
        if self._tok is not None:
            return len(self._tok.encode(text, add_special_tokens=False))
        return int(round(len(_WORD.findall(text)) * 1.3))

    def truncate(self, text, n):
        if self._tok is not None:
            ids = self._tok.encode(text, add_special_tokens=False)
            return text if len(ids) <= n else self._tok.decode(ids[:n])
        out, used = [], 0
        for m in re.finditer(r"\S+\s*", text):
            c = self.count(m.group(0))
            if used + c > n:
                break
            out.append(m.group(0)); used += c
        return "".join(out).rstrip()
