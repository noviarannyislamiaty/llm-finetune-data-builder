"""Synthetic raw data for a fictional consumer-electronics help desk ("Voltana").

Everything here is invented. The generator deliberately injects the kinds of
noise a real support export contains so the curation pipeline has work to do:
exact duplicates, near duplicates, PII, greeting/closing boilerplate, HTML
fragments, toxic messages, agent refusals, non-English turns and one-word turns.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

BRAND = "Voltana"

PRODUCTS = {
    "audio": ["Aurora X2 earbuds", "Lumen 300 soundbar", "Echo-less ANC headphones"],
    "wearables": ["Pulse 4 smartwatch", "Stride fitness band"],
    "computing": ["Nimbus 7 tablet", "Quill 14 laptop"],
    "networking": ["Orbit mesh router", "Orbit range extender"],
    "home": ["Halo smart bulb", "Hearth smart thermostat"],
}

# category -> list of (issue sentence, list of candidate resolution steps)
ISSUES = {
    "battery": [
        ("My {p} battery drains from full to empty in about {n} hours.",
         ["Open Settings > Battery and turn on Adaptive Charging.",
          "Disable always-on display or continuous heart-rate sensing if your device supports it.",
          "Update to the latest firmware from the companion app.",
          "Run one full discharge and recharge cycle to recalibrate the battery gauge.",
          "If capacity is still below 80% after calibration, request a battery health check."]),
        ("The {p} will not charge when I plug it in.",
         ["Try a different USB-C cable and a 20 W or higher adapter.",
          "Clean the charging port gently with a dry soft brush.",
          "Hold the power button for 15 seconds to force a restart while connected.",
          "Check whether the charging LED blinks amber, which means the battery is too cold."]),
    ],
    "connectivity": [
        ("My {p} keeps disconnecting from Bluetooth every {n} minutes.",
         ["Remove the device from your phone's Bluetooth list and pair it again.",
          "Turn off battery optimisation for the companion app.",
          "Keep the device within 10 metres and away from microwave ovens.",
          "Reset the network module from Settings > Connections > Reset."]),
        ("The {p} cannot find my Wi-Fi network during setup.",
         ["Make sure the router broadcasts a 2.4 GHz band, which setup requires.",
          "Move the device closer to the router for the first pairing.",
          "Temporarily disable band steering on the router.",
          "Restart the router and the device, then retry setup in the app."]),
    ],
    "setup": [
        ("How do I set up my new {p} with the app?",
         ["Install the companion app and create or sign in to your account.",
          "Tap Add Device and choose your product from the list.",
          "Hold the device near your phone until the pairing code appears.",
          "Confirm the code, then follow the on-screen calibration steps."]),
        ("I want to transfer my settings from my old device to the {p}.",
         ["Open the app on the old device and choose Back Up Now.",
          "Sign in to the same account on the new device.",
          "Select Restore from Backup during the welcome screen.",
          "Keep both devices on Wi-Fi until the restore finishes."]),
    ],
    "firmware": [
        ("The firmware update on my {p} is stuck at {n} percent.",
         ["Keep the device on the charger for the whole update.",
          "Wait 20 minutes; large updates pause while they verify files.",
          "If it is still stuck, hold power and volume down for 10 seconds to restart.",
          "Retry the update from Settings > System > Software Update."]),
        ("After the last update my {p} feels slow.",
         ["Restart the device once to finish post-update optimisation.",
          "Clear the app cache from Settings > Storage.",
          "Check for a follow-up patch release in the app.",
          "If it stays slow, back up and perform a factory reset."]),
    ],
    "audio": [
        ("There is a crackling sound from my {p} at high volume.",
         ["Lower the equaliser bass boost by two steps.",
          "Update the firmware, which includes a distortion fix.",
          "Test with a different audio source to rule out a bad file.",
          "If crackling continues on all sources, start a warranty claim."]),
        ("The noise cancelling on my {p} is weaker in one ear.",
         ["Clean the outer microphone mesh with a dry brush.",
          "Run the fit test in the companion app.",
          "Switch the ear tips to a size that seals better.",
          "Reset the noise cancelling calibration from Sound > ANC > Calibrate."]),
    ],
    "returns": [
        ("I would like to return my {p}; it arrived {n} days ago.",
         ["Returns are accepted within 30 days of delivery.",
          "Start the request from Orders > Return Item in your account.",
          "Pack the device with all accessories in its original box.",
          "A refund is issued to the original payment method within 5 business days after inspection."]),
        ("My {p} arrived with a cracked screen.",
         ["Take a photo of the damage and the outer box.",
          "Open a damaged-on-arrival request from Orders > Report a Problem.",
          "We will send a prepaid label and ship a replacement right away.",
          "You do not need to wait for the damaged unit to arrive before the replacement ships."]),
    ],
}

OPENERS = ["Hi,", "Hello,", "Hey there,", "Good morning,", ""]
FOLLOWUPS = [
    "Do I lose my data if I do that?",
    "How long does that usually take?",
    "Is this covered by the warranty?",
    "What should I do if that does not work?",
]
FOLLOWUP_ANSWERS = {
    "Do I lose my data if I do that?": "No data is removed by these steps. Only a factory reset erases data, so back up first if you ever need one.",
    "How long does that usually take?": "Most people finish these steps in about ten minutes; firmware updates can take up to thirty minutes.",
    "Is this covered by the warranty?": "Yes, hardware faults are covered for 24 months from the delivery date, and you can check status under Orders > Warranty.",
    "What should I do if that does not work?": "Reply in this chat with the firmware version shown under Settings > About and we will arrange a diagnostic or replacement.",
}
GREETINGS = [
    f"Thank you for contacting {BRAND} Support. My name is Riley and I will be helping you today.",
    f"Thanks for reaching out to {BRAND} Support! I'm Sam, happy to help.",
    f"Welcome to {BRAND} Support. This is Jordan.",
]
CLOSINGS = [
    "Is there anything else I can help you with today?",
    f"Thank you for choosing {BRAND}. Have a great day!",
    "Please rate this chat after it closes. Goodbye!",
]
HOLDING = [
    "Let me check that for you. One moment please.",
    "Please hold on while I look into this.",
]
TOXIC = [
    "This is useless garbage and you are an idiot.",
    "Shut up and just fix it, moron.",
    "Your stupid product is trash.",
]
REFUSALS = [
    "I'm sorry, but I can't help with that request.",
    "Unfortunately I am unable to assist with this. As an AI assistant I cannot access your device.",
]
NON_ENGLISH = [
    ("Mi {p} no se conecta al wifi desde ayer, que puedo hacer?",
     "Por favor reinicie el router y el dispositivo y vuelva a intentarlo desde la aplicacion."),
    ("Mein {p} laedt nicht mehr, was kann ich tun?",
     "Bitte verwenden Sie ein anderes Kabel und starten Sie das Geraet neu, waehrend es angeschlossen ist."),
]
FIRST = ["Alex", "Maya", "Chris", "Dana", "Lee", "Noor", "Pat", "Kim"]
LAST = ["Rivers", "Okafor", "Lindqvist", "Moreau", "Tanaka", "Silva"]


def _pii_line(rng: random.Random) -> str:
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    kind = rng.randrange(3)
    if kind == 0:
        user = name.lower().replace(" ", ".")
        return f"My email is {user}@example.com if you need it."
    if kind == 1:
        return f"You can call me back at +1 555 {rng.randint(100, 999)} {rng.randint(1000, 9999)}."
    return f"My order number is VT-{rng.randint(100000, 999999)}, name {name}."


def _product_for(category: str, rng: random.Random) -> str:
    pool = {
        "battery": PRODUCTS["wearables"] + PRODUCTS["computing"] + PRODUCTS["audio"][:1],
        "connectivity": PRODUCTS["networking"] + PRODUCTS["audio"] + PRODUCTS["home"],
        "setup": sum(PRODUCTS.values(), []),
        "firmware": sum(PRODUCTS.values(), []),
        "audio": PRODUCTS["audio"],
        "returns": sum(PRODUCTS.values(), []),
    }[category]
    return rng.choice(pool)


def _answer(steps: list[str], rng: random.Random) -> str:
    k = rng.randint(2, len(steps))
    chosen = steps[:k] if rng.random() < 0.6 else rng.sample(steps, k)
    lead = rng.choice(["Here is what usually fixes this:", "Please try these steps:",
                       "Let's sort this out.", "Thanks for the details."])
    body = " ".join(f"{i + 1}) {s}" for i, s in enumerate(chosen))
    return f"{lead} {body}"


def make_transcript(idx: int, rng: random.Random) -> dict:
    category = rng.choice(list(ISSUES))
    template, steps = rng.choice(ISSUES[category])
    product = _product_for(category, rng)
    if "one ear" in template:
        product = rng.choice([PRODUCTS["audio"][0], PRODUCTS["audio"][2]])
    issue = template.format(p=product, n=rng.randint(2, 90))
    opener = rng.choice(OPENERS)
    customer = f"{opener} {issue[0].lower() + issue[1:]}" if opener else issue
    if rng.random() < 0.3:
        customer += " " + _pii_line(rng)
    if rng.random() < 0.08:
        customer = f"<p>{customer}</p>  &nbsp;"
    turns = [
        {"speaker": "agent", "text": rng.choice(GREETINGS)},
        {"speaker": "customer", "text": customer},
    ]
    r = rng.random()
    if r < 0.04:
        turns.append({"speaker": "agent", "text": rng.choice(REFUSALS)})
    else:
        turns.append({"speaker": "agent", "text": _answer(steps, rng)})
    if rng.random() < 0.05:
        turns.append({"speaker": "customer", "text": rng.choice(TOXIC)})
        turns.append({"speaker": "agent", "text": "I understand you're frustrated. Let's keep going with the next step."})
    if rng.random() < 0.55:
        fu = rng.choice(FOLLOWUPS)
        turns.append({"speaker": "customer", "text": fu})
        if rng.random() < 0.08:  # holding message only, no real answer
            turns.append({"speaker": "agent", "text": rng.choice(HOLDING)})
        else:
            turns.append({"speaker": "agent", "text": FOLLOWUP_ANSWERS[fu]})
    if rng.random() < 0.15:
        turns.append({"speaker": "customer", "text": rng.choice(["ok", "thanks", "k thx"])})
        turns.append({"speaker": "agent", "text": rng.choice(["You're welcome!", "Glad I could help."])})
    turns.append({"speaker": "agent", "text": rng.choice(CLOSINGS)})
    return {"id": f"T{idx:05d}", "source": "transcript", "category": category,
            "product": product, "turns": turns}


def make_non_english(idx: int, rng: random.Random) -> dict:
    q, a = rng.choice(NON_ENGLISH)
    product = rng.choice(sum(PRODUCTS.values(), []))
    return {"id": f"T{idx:05d}", "source": "transcript", "category": "connectivity",
            "product": product,
            "turns": [{"speaker": "customer", "text": q.format(p=product)},
                      {"speaker": "agent", "text": a}]}


def near_duplicate(rec: dict, rng: random.Random, new_id: str) -> dict:
    """Copy a transcript with cosmetic edits (casing, punctuation, filler words)."""
    out = json.loads(json.dumps(rec))
    out["id"] = new_id
    for t in out["turns"]:
        if t["speaker"] == "customer":
            txt = t["text"]
            edit = rng.randrange(3)
            if edit == 0:
                txt = txt.replace(".", "!", 1)
            elif edit == 1:
                txt = "Hi again, " + txt[0].lower() + txt[1:]
            else:
                txt = txt + " Thanks."
            t["text"] = txt
    return out


def make_articles(rng: random.Random) -> list[dict]:
    arts = []
    n = 0
    for category, items in ISSUES.items():
        for template, steps in items:
            pool = {_product_for(category, random.Random(k)) for k in range(6)}
            if "one ear" in template:
                pool = {PRODUCTS["audio"][0], PRODUCTS["audio"][2]}
            for product in sorted(pool):
                title = template.format(p=product, n="several").rstrip("?.")
                body = (f"<h2>{title}</h2>\n<ol>" + "".join(f"<li>{s}</li>" for s in steps)
                        + "</ol>\n<p>Was this article helpful? Yes / No</p>")
                arts.append({"id": f"A{n:04d}", "source": "article", "category": category,
                             "product": product, "title": title, "body": body})
                n += 1
    rng.shuffle(arts)
    return arts


def generate(n_transcripts: int = 700, seed: int = 7) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    transcripts: list[dict] = []
    for i in range(n_transcripts):
        r = rng.random()
        if transcripts and r < 0.07:  # exact duplicate export row
            dup = json.loads(json.dumps(rng.choice(transcripts)))
            dup["id"] = f"T{i:05d}"
            transcripts.append(dup)
        elif transcripts and r < 0.17:
            transcripts.append(near_duplicate(rng.choice(transcripts), rng, f"T{i:05d}"))
        elif r < 0.21:
            transcripts.append(make_non_english(i, rng))
        else:
            transcripts.append(make_transcript(i, rng))
    return transcripts, make_articles(rng)


def write_raw(out_dir: str | Path, n_transcripts: int = 700, seed: int = 7) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    transcripts, articles = generate(n_transcripts, seed)
    with open(out / "transcripts.jsonl", "w", encoding="utf-8") as f:
        for t in transcripts:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with open(out / "articles.jsonl", "w", encoding="utf-8") as f:
        for a in articles:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    return {"transcripts": len(transcripts), "articles": len(articles)}
