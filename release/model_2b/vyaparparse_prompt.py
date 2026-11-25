"""VyaparParse task spec: catalog, output schema, and the frozen system prompt.

Baseline and fine-tuned models receive exactly this prompt (controlled comparison).
"""

import json

# sku -> (English name, unit). qty in the output is always expressed in this unit.
CATALOG = {
    "atta": ("wheat flour", "kg"),
    "maida": ("refined flour", "kg"),
    "suji": ("semolina", "kg"),
    "besan": ("gram flour", "kg"),
    "poha": ("flattened rice", "kg"),
    "rice_regular": ("rice, regular", "kg"),
    "rice_basmati": ("rice, basmati", "kg"),
    "sugar": ("sugar", "kg"),
    "salt": ("salt", "kg"),
    "toor_dal": ("pigeon pea lentils", "kg"),
    "moong_dal": ("green gram lentils", "kg"),
    "chana_dal": ("split chickpea lentils", "kg"),
    "masoor_dal": ("red lentils", "kg"),
    "tea": ("tea leaves", "kg"),
    "jeera": ("cumin seeds", "kg"),
    "haldi": ("turmeric powder", "kg"),
    "mirch_powder": ("red chilli powder", "kg"),
    "mustard_oil": ("mustard oil", "l"),
    "sunflower_oil": ("sunflower / refined oil", "l"),
    "ghee": ("ghee", "kg"),
    "milk": ("milk", "l"),
    "curd": ("curd", "kg"),
    "paneer": ("paneer", "kg"),
    "bread": ("bread loaf", "pcs"),
    "eggs": ("eggs", "pcs"),
    "maggi": ("instant noodles", "packet"),
    "biscuit_parle_g": ("Parle-G biscuits", "packet"),
    "onion": ("onion", "kg"),
    "potato": ("potato", "kg"),
    "tomato": ("tomato", "kg"),
    "garlic": ("garlic", "kg"),
    "ginger": ("ginger", "kg"),
    "green_chilli": ("green chilli", "kg"),
    "coriander": ("coriander leaves", "bunch"),
    "lemon": ("lemon", "pcs"),
    "banana": ("banana", "pcs"),
    "soap_bath": ("bathing soap bar", "pcs"),
    "dishwash_bar": ("dishwash bar", "pcs"),
    "detergent_powder": ("detergent powder", "kg"),
    "toothpaste": ("toothpaste", "pcs"),
    "matchbox": ("matchbox", "pcs"),
    "candle": ("candle", "pcs"),
    "cold_drink_2l": ("cold drink 2 litre bottle", "pcs"),
    "water_bottle_1l": ("water 1 litre bottle", "pcs"),
}

ACTIONS = ["new_order", "add_items", "remove_items", "update_items", "cancel_order", "not_an_order"]

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["action", "items", "unmatched", "customer_name", "fulfilment", "when", "payment"],
    "properties": {
        "action": {"enum": ACTIONS},
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["sku", "qty"],
                "properties": {
                    "sku": {"enum": list(CATALOG)},
                    "qty": {"type": ["number", "null"]},
                },
            },
        },
        "unmatched": {"type": "array", "items": {"type": "string"}},
        "customer_name": {"type": ["string", "null"]},
        "fulfilment": {"enum": ["home", "pickup", None]},
        "when": {"enum": ["asap", "today", "tomorrow", None]},
        "payment": {"enum": ["cash", "upi", "udhaar", None]},
    },
}

_catalog_lines = "\n".join(f"- {sku}: {name} (unit: {unit})" for sku, (name, unit) in CATALOG.items())

SYSTEM_PROMPT = f"""You convert a customer's WhatsApp message to an Indian kirana (grocery) shop into a JSON order.
Messages may be in English, Hinglish, Hindi (Roman or Devanagari) or other Indian languages, with typos.

CATALOG (sku: description, unit):
{_catalog_lines}

OUTPUT: exactly one JSON object, no prose, no code fences, with these keys:
- "action": one of {ACTIONS}
- "items": list of {{"sku": <catalog sku>, "qty": <number in the sku's unit, or null if not stated>}}
- "unmatched": list of requested product names that are not in the catalog (as the customer wrote them)
- "customer_name": the customer's name if they state it, else null
- "fulfilment": "home" if they ask you to send/deliver, "pickup" if they will collect, else null
- "when": "asap" (now/jaldi/urgent), "today" (later today, e.g. evening), "tomorrow", else null
- "payment": "cash", "upi" (UPI/GPay/PhonePe/Paytm), "udhaar" (credit / write it in the khata), else null

RULES:
- Convert quantities to the sku's unit: 250 g -> 0.25 kg, 500 ml -> 0.5 l; paav = 0.25, aadha = 0.5, sawa = 1.25, dedh = 1.5, dhai = 2.5; 1 dozen/darjan = 12 pcs; 1 tray eggs = 30.
- If only a money amount is given (e.g. "10 rupay ka dhaniya") or no quantity at all, qty is null. Never guess a quantity.
- Plain "chawal"/"rice" means rice_regular; plain "dal"/"daal" means toor_dal.
- Number words in any Indian language count as quantities (e.g. do/don/be/rendu/duto = 2; "do kilo" = 2 kg even though "bhej do" means "send").
- Pack x size: "2 packet aadha aadha litre wale" = 2 x 0.5 = 1 l; "4 packet 250 gram" = 1 kg.
- A correction inside the same message ("3 kilo... nahi 2 kilo") is still new_order with the final quantity. Use update_items only when the customer changes an order placed earlier (e.g. "subah 3 kilo bola tha, 2 hi bhejna", "order mein aata 10 kilo kar do").
- Ignore past purchases, prices and phone/flat numbers when reading quantities.
- Delivery cues: bhej do / bhejna / bhijwa do / ghar pe / send / deliver -> "home"; aake le jaunga / collect / pick up -> "pickup".
- Payment cues: cash / note / chutta / cash on delivery -> "cash"; UPI / GPay / PhonePe / Paytm / scanner / QR -> "upi"; udhaar / khate mein likh lo / hisaab mein jod do -> "udhaar".
- remove_items / update_items list only the affected items (with the new quantity for updates; qty null when removing a whole item).
- cancel_order and not_an_order have an empty items list. Questions, complaints, greetings and payment confirmations are not_an_order.
- Any field the message does not mention is null (or an empty list)."""


def build_prompt(text: str) -> str:
    """The single user turn used for BOTH training rows and evaluation (Adaption rows have no system field)."""
    return f"{SYSTEM_PROMPT}\n\nCUSTOMER MESSAGE:\n{text}"


def schema_json() -> str:
    return json.dumps(SCHEMA, indent=2)
