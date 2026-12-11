"""Small schema and framing checks. Real network cases live in experiments/http_live.py."""
import json

import pytest
from pydantic import ValidationError

from tinygpt.serving import GenerateBody, ServerLimits, sse_frame


@pytest.mark.parametrize("data", [
    {"max_new_tokens":True}, {"max_new_tokens":129}, {"temperature":float("nan")},
    {"top_p":True}, {"model_path":"private.pt"}, {"cache":"latest"}, {"prompt":""}
])
def test_strict_parameters(data):
    with pytest.raises(ValidationError):
        GenerateBody.model_validate({"prompt":"The test"} | data)


def test_sse_escapes_line_breaks_and_utf8_chunk_edges():
    body={"text_snapshot":"第一个\n第二个🧪","token_id":1}
    frame=sse_frame("delta",body).encode("utf-8")
    from codecs import getincrementaldecoder
    codec=getincrementaldecoder("utf-8")()
    reconstructed="".join(codec.decode(frame[i:i+1]) for i in range(len(frame)))+codec.decode(b"",final=True)
    assert reconstructed.splitlines()[0]=="event: delta"
    assert json.loads(reconstructed.splitlines()[1][6:])==body
    assert reconstructed.endswith("\n\n")


def test_limits_reject_nonfinite_and_negative():
    with pytest.raises(ValueError):
        ServerLimits(deadline=float("inf"))
    with pytest.raises(ValueError):
        ServerLimits(waiting=-1)
