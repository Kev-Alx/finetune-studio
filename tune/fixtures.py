import csv
import io
import json
import struct
import zlib

from .catalog import TASKS

SUPPORT = {
    "billing": ["charged twice", "need a receipt", "wrong amount on invoice", "refund is missing",
                "card payment failed", "billing date changed", "unexpected renewal", "tax on the invoice"],
    "access": ["password did not reset", "locked out of account", "login link expired", "2FA code did not arrive",
               "cannot sign in", "need to change my email", "authentication failed", "lost my recovery codes"],
}
PLACES = ["Arden", "Bristol", "Crescent", "Dover", "Elmwood", "Fairview", "Glen", "Harbor", "Ivy", "Juniper", "Kingston", "Lincoln"]
TRANSLATIONS = [
    ("The train arrives at noon.", "Der Zug kommt um zwölf Uhr an."),
    ("I would like a cup of tea.", "Ich möchte eine Tasse Tee."),
    ("The book is on the table.", "Das Buch liegt auf dem Tisch."),
    ("The market opens on Monday.", "Der Markt öffnet am Montag."),
    ("We walked through the park.", "Wir sind durch den Park gegangen."),
    ("Could you open the window?", "Könnten Sie das Fenster öffnen?"),
    ("She lives near the river.", "Sie wohnt in der Nähe des Flusses."),
    ("The bus stops at the station.", "Der Bus hält am Bahnhof."),
    ("Please bring a glass of water.", "Bitte bringen Sie ein Glas Wasser."),
    ("I bought bread this morning.", "Ich habe heute Morgen Brot gekauft."),
    ("The keys are in my pocket.", "Die Schlüssel sind in meiner Tasche."),
    ("We are here on vacation.", "Wir sind hier im Urlaub."),
]


def sample_rows(task):
    if task == "text-classification":
        return [{"text": text, "target": label} for label, texts in SUPPORT.items() for text in texts]
    if task == "text-regression":
        return [{"text": f"The stay at {place} was {'excellent' if index % 2 else 'disappointing'}.",
                 "target": 4 + index % 3 / 2 if index % 2 else 1 + index % 3 / 2}
                for index, place in enumerate(PLACES)]
    if task == "tabular-classification":
        return [{"monthly_usage": i * 4, "plan": "pro" if i % 2 else "basic",
                 "target": "active" if i >= 8 else "inactive"} for i in range(1, 17)]
    if task == "tabular-regression":
        return [{"distance_km": i, "zone": "central" if i % 2 else "outer", "target": 8 + i * 2 + i % 2}
                for i in range(1, 17)]
    if task == "translation":
        return [{"source": source, "target": target} for source, target in TRANSLATIONS]
    if task == "summarization":
        return [{"document": f"The {place} library extended its hours to {i + 5} pm on weekdays. "
                             "The decision follows feedback from the spring pilot.",
                 "summary": f"{place} library will close at {i + 5} pm on weekdays."} for i, place in enumerate(PLACES)]
    if task == "question-answering":
        return [{"context": f"The {place} library opens at nine on weekdays and at ten on Saturdays.",
                 "question": "When does the library open on weekdays?", "answer": "nine",
                 "answer_start": len(f"The {place} library opens at ")} for place in PLACES]
    if task == "llm":
        return [{"prompt": f"Write a short greeting for a new customer named {place}.",
                 "response": f"Welcome, {place}! We're glad you're here."} for place in PLACES]
    return [{"image_id": f"shape-{i + 1}.png", "label": "stripe" if i % 2 else "square"} for i in range(12)]


def _png(index):
    def chunk(name, value):
        return struct.pack(">I", len(value)) + name + value + struct.pack(">I", zlib.crc32(name + value))

    pixels = bytearray()
    for y in range(48):
        pixels.append(0)
        for x in range(48):
            foreground = 9 + index < x < 30 + index and (index % 2 or 9 < y < 37)
            pixels.extend((38 + index * 4, 87, 239) if foreground else (229, 237, 249))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 48, 48, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


def fixture(task, template=False):
    rows = sample_rows(task)
    if "csv" in TASKS[task]["formats"]:
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows[:1] if template else rows)
        return {"examples.csv": buffer.getvalue().encode()}
    selected = rows[:1] if template else rows
    files = {"examples.jsonl": "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected).encode()}
    if task == "image-classification" and not template:
        files.update({row["image_id"]: _png(i) for i, row in enumerate(rows)})
    return files
