from ftdata.text import (approx_tokens, example_tokens, normalize, scrub_pii, segment_article,
                         segment_transcript, strip_boilerplate, to_chat_record)


def test_normalize_strips_html_and_whitespace():
    assert normalize("<p>Hello&nbsp;&amp;   world</p>\n") == "Hello & world"


def test_normalize_nfkc():
    assert normalize("\uff21\uff22") == "AB"  # full-width letters


def test_strip_boilerplate_greeting_and_closing():
    t = "Thank you for contacting Voltana Support. My name is Riley and I will be helping you today."
    assert strip_boilerplate(t) == ""
    assert strip_boilerplate("Try a reset. Is there anything else I can help you with today?") == "Try a reset."


def test_strip_boilerplate_keeps_refusal_wording():
    t = "I'm sorry, but I can't help with that request."
    assert strip_boilerplate(t) == t


def test_scrub_pii_email_phone_order_name():
    t, n = scrub_pii("Mail alex.rivers@example.com or +1 555 123 4567. Order VT-123456, name Alex Rivers.")
    assert "[EMAIL]" in t and "[PHONE]" in t and "[ORDER_ID]" in t
    assert "example.com" not in t and "4567" not in t
    assert n >= 3


def test_scrub_pii_leaves_normal_numbers():
    t, n = scrub_pii("Stuck at 59 percent after 20 minutes.")
    assert n == 0 and t == "Stuck at 59 percent after 20 minutes."


def _transcript():
    return {"id": "T1", "category": "battery", "turns": [
        {"speaker": "agent", "text": "Welcome to Voltana Support. This is Jordan."},
        {"speaker": "customer", "text": "My watch will not charge."},
        {"speaker": "customer", "text": "My email is a.b@example.com if you need it."},
        {"speaker": "agent", "text": "Please try these steps: 1) Use another cable. 2) Restart it."},
        {"speaker": "customer", "text": "How long does that usually take?"},
        {"speaker": "agent", "text": "About ten minutes in most cases."},
        {"speaker": "agent", "text": "Have a great day!"},
    ]}


def test_segment_transcript_pairs_and_history():
    ex, pii = segment_transcript(_transcript())
    assert len(ex) == 2
    assert pii == 1
    assert ex[0]["history"] == []
    assert "[EMAIL]" in ex[0]["prompt"] and "will not charge" in ex[0]["prompt"]
    assert ex[1]["history"][0]["role"] == "user" and ex[1]["history"][1]["role"] == "assistant"
    assert "Have a great day" not in ex[1]["response"]


def test_segment_article():
    rec = {"id": "A1", "category": "setup", "title": "How do I set up my new tablet with the app?",
           "body": "<h2>x</h2><ol><li>Install the app.</li><li>Tap Add Device.</li></ol><p>Was this article helpful? Yes / No</p>"}
    [ex] = segment_article(rec)
    assert ex["prompt"].endswith("?")
    assert ex["response"] == "Please try these steps: 1) Install the app. 2) Tap Add Device."


def test_approx_tokens_monotonic_and_zero():
    assert approx_tokens("") == 0
    short, long = approx_tokens("reset the router"), approx_tokens("reset the router " * 20)
    assert 0 < short < long


def test_chat_record_shape():
    ex, _ = segment_transcript(_transcript())
    rec = to_chat_record(ex[1])
    roles = [m["role"] for m in rec["messages"]]
    assert roles == ["system", "user", "assistant", "user", "assistant"]
    assert rec["metadata"]["conversation_id"] == "T1"
    assert example_tokens(ex[1]) > example_tokens(ex[0])
