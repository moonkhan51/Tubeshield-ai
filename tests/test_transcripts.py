from modules.transcripts import parse_vtt_or_srt, segments_to_text


def test_parse_vtt_preserves_timestamp_and_text():
    content = b"""WEBVTT

00:00:01.000 --> 00:00:04.000
First timestamped caption

00:00:04.500 --> 00:00:06.000
Second caption
"""
    segments = parse_vtt_or_srt("sample.vtt", content)

    assert len(segments) == 2
    assert segments[0].start == 1.0
    assert segments[0].duration == 3.0
    assert segments[1].text == "Second caption"
    assert "[00:00:01] First timestamped caption" in segments_to_text(segments)


def test_parse_srt_preserves_timestamp_and_text():
    content = b"""1
00:00:01,000 --> 00:00:02,500
A sample transcript

2
00:00:03,000 --> 00:00:04,000
Another line
"""
    segments = parse_vtt_or_srt("sample.srt", content)

    assert len(segments) == 2
    assert segments[0].duration == 1.5
