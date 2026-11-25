"""Programmatic training-data generator: labels are correct by construction.

We sample the gold JSON first, then render a customer message from it using
alias tables, quantity phrasings, frames, and distractor injections.
Never reads eval/testset.jsonl except to drop accidental near-duplicates.

Usage: uv run python data/gen_synth.py --n 4000 --seed 7 -> data/synth/synth_<seed>.jsonl
"""

import argparse
import json
import random
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vyapar.spec import CATALOG, SCHEMA  # noqa: E402

import jsonschema  # noqa: E402

# ---------------------------------------------------------------- aliases (Roman Hinglish, Devanagari, regional, brands)
ALIASES = {
    "atta": ["atta", "aata", "aataa", "gehu ka atta", "chakki atta", "wheat flour", "आटा", "kanik"],
    "maida": ["maida", "maidaa", "मैदा", "refined flour"],
    "suji": ["suji", "sooji", "rava", "rawa", "semolina", "सूजी"],
    "besan": ["besan", "basen", "gram flour", "बेसन", "chane ka aata"],
    "poha": ["poha", "pohe", "chiwda", "flattened rice", "पोहा"],
    "rice_regular": ["chawal", "rice", "chaval", "arisi", "bhaat ke chawal", "चावल", "sona masoori"],
    "rice_basmati": ["basmati", "basmati chawal", "basmati rice", "बासमती चावल"],
    "sugar": ["cheeni", "chini", "chinni", "shakkar", "sugar", "suger", "khand", "साखर", "चीनी"],
    "salt": ["namak", "salt", "tata namak", "मीठ", "नमक", "uppu"],
    "toor_dal": ["toor dal", "tuvar dal", "arhar dal", "arhar", "dal", "daal", "तूर दाल", "अरहर दाल"],
    "moong_dal": ["moong dal", "moong", "mung dal", "मूंग दाल", "pesarattu dal"],
    "chana_dal": ["chana dal", "chane ki daal", "chana daal", "चना दाल"],
    "masoor_dal": ["masoor dal", "masoor", "malka masoor", "मसूर दाल", "lal daal"],
    "tea": ["chai patti", "chaipatti", "tea", "chai", "tata tea", "red label", "चाय पत्ती"],
    "jeera": ["jeera", "jira", "zeera", "cumin", "जीरा"],
    "haldi": ["haldi", "haldi powder", "turmeric", "हल्दी", "halad"],
    "mirch_powder": ["lal mirch powder", "mirch powder", "lal mirch", "chilli powder", "लाल मिर्च पाउडर"],
    "mustard_oil": ["sarson ka tel", "sarso tel", "sarson tel", "mustard oil", "kachi ghani", "सरसों का तेल"],
    "sunflower_oil": ["refined", "refined tel", "sunflower oil", "fortune oil", "sunflower tel", "रिफाइंड तेल"],
    "ghee": ["ghee", "desi ghee", "ghi", "घी", "amul ghee"],
    "milk": ["doodh", "dudh", "milk", "amul taaza", "दूध", "paal", "dudh packet"],
    "curd": ["dahi", "curd", "दही", "doi", "mosaru"],
    "paneer": ["paneer", "panir", "पनीर", "cottage cheese"],
    "bread": ["bread", "double roti", "pav bread", "ब्रेड", "bread packet"],
    "eggs": ["ande", "anda", "egg", "eggs", "अंडे", "dim", "motte"],
    "maggi": ["maggi", "maggie", "magi", "noodles", "मैगी"],
    "biscuit_parle_g": ["parle g", "parle-g", "parleji", "parle g biscuit", "पारले जी"],
    "onion": ["pyaaz", "pyaj", "kanda", "onion", "प्याज़", "vengayam", "peyaj"],
    "potato": ["aloo", "alu", "batata", "potato", "आलू", "aalu"],
    "tomato": ["tamatar", "tamater", "tomato", "टमाटर", "thakkali"],
    "garlic": ["lehsun", "lahsun", "garlic", "लहसुन", "lasun"],
    "ginger": ["adrak", "ginger", "अदरक", "ale"],
    "green_chilli": ["hari mirch", "green chilli", "mirchi", "हरी मिर्च", "hirvi mirchi"],
    "coriander": ["dhaniya", "dhania", "kothmir", "coriander", "धनिया", "kothimbir"],
    "lemon": ["nimbu", "lemon", "limbu", "नींबू", "lebu"],
    "banana": ["kela", "kele", "banana", "केले", "kol"],
    "soap_bath": ["nahane ka sabun", "sabun", "soap", "lifebuoy", "lux", "नहाने का साबुन"],
    "dishwash_bar": ["bartan wala sabun", "vim bar", "bartan dhone ka sabun", "dishwash bar", "बर्तन का साबुन"],
    "detergent_powder": ["surf", "detergent", "washing powder", "kapde dhone ka powder", "nirma", "सर्फ"],
    "toothpaste": ["toothpaste", "colgate", "manjan", "paste", "टूथपेस्ट"],
    "matchbox": ["machis", "matchbox", "maachis", "माचिस", "agarpetti nahi machis"],
    "candle": ["mombatti", "candle", "मोमबत्ती", "candles"],
    "cold_drink_2l": ["2 litre cold drink", "cold drink 2 litre wali", "2L coke", "thums up 2 litre", "2 ltr pepsi"],
    "water_bottle_1l": ["paani ki bottle", "water bottle", "bisleri", "paani ki botal", "पानी की बोतल"],
}
# 'agarpetti nahi machis' is awkward; drop it
ALIASES["matchbox"].remove("agarpetti nahi machis")

UNMATCHED = ["bournvita", "kurkure", "kaju", "badam", "chips", "horlicks", "dettol liquid", "ice cream", "dairy milk",
             "pepsodent brush", "agarbatti", "harpic", "shampoo bottle", "kishmish", "hing", "elaichi", "rajma",
             "soya chunks", "sabudana", "lays", "frooti", "mopping liquid", "jam", "ketchup", "oats"]

HINDI_NUM = {1: ["ek", "1"], 2: ["do", "2"], 3: ["teen", "3"], 4: ["char", "4"], 5: ["paanch", "5"], 6: ["chhe", "6"],
             7: ["saat", "7"], 8: ["aath", "8"], 10: ["das", "10"], 12: ["barah", "12"], 15: ["pandrah", "15"], 20: ["bees", "20"]}

KG_WORDS = ["kg", "kilo", "kilo", "kgs", "kg", "किलो"]
L_WORDS = ["litre", "ltr", "l", "liter", "लीटर"]


REGIONAL_NUM = {
    1: ["oru", "ekta", "okati", "ek"], 2: ["rendu", "duto", "don", "be", "do"], 3: ["moonu", "tinte", "teen", "tran"],
    4: ["naalu", "charte", "chaar", "naalugu"], 5: ["anju", "paanchta", "paach", "aidu"], 6: ["aaru", "chhoyta", "saha", "cha"],
    10: ["pathu", "dosh", "daha", "das"],
}


def num_word(n, rng):
    opts = HINDI_NUM.get(n, [str(n)])
    if n in REGIONAL_NUM and rng.random() < 0.3:
        return rng.choice(REGIONAL_NUM[n])
    if n == 2 and rng.random() < 0.3:  # "do" = 2, deliberately colliding with "bhej do"/"de do"
        return "do"
    return rng.choice(opts + [str(n)])


# fractional kg/l phrasings: value -> list of renderers(unit_words)
def render_mass(q, unit, rng):
    """Render a kg or l quantity. Returns surface string."""
    w = rng.choice(KG_WORDS if unit == "kg" else L_WORDS)
    small = "gram" if unit == "kg" else "ml"
    small_opts = [small, "gm", "g"] if unit == "kg" else ["ml", "ML"]
    frac = {
        0.25: [f"paav {w}", f"250 {rng.choice(small_opts)}", f"250{rng.choice(small_opts)}", f"quarter {w}"],
        0.5: [f"aadha {w}", f"adha {w}", f"500 {rng.choice(small_opts)}", f"half {w}", f"1/2 {w}", f"0.5 {w}"],
        0.75: [f"teen paav", f"750 {rng.choice(small_opts)}", f"paune {w}"],
        1.25: [f"sawa {w}", f"1.25 {w}", f"1 {w} 250 {rng.choice(small_opts)}"],
        1.5: [f"dedh {w}", f"dedh {w}", f"1.5 {w}", f"1 {w} 500 {rng.choice(small_opts)}"],
        1.75: [f"paune do {w}", f"1.75 {w}", f"1 {w} 750 {rng.choice(small_opts)}"],
        2.5: [f"dhai {w}", f"dhaai {w}", f"2.5 {w}", f"2 {w} 500 {rng.choice(small_opts)}"],
        0.1: [f"100 {rng.choice(small_opts)}", f"100{rng.choice(small_opts)}"],
        0.2: [f"200 {rng.choice(small_opts)}"],
        0.05: [f"50 {rng.choice(small_opts)}"],
    }
    if q in frac:
        return rng.choice(frac[q])
    n = int(q)
    return rng.choice([f"{num_word(n, rng)} {w}", f"{n}{w}", f"{n} {w}"])


def render_count(q, sku, unit, rng):
    n = int(q)
    if sku in ("eggs", "banana") and n in (6, 12, 24, 30):
        opts = {6: ["aadha darjan", "half dozen", "6"], 12: ["ek darjan", "1 dozen", "1 darjan", "12"],
                24: ["do darjan", "2 dozen", "24"], 30: ["1 tray", "ek tray", "30"]}[n]
        if n == 30 and sku != "eggs":
            opts = ["30"]
        return rng.choice(opts)
    word = {"packet": ["packet", "pkt", "packet", ""], "bunch": ["gaddi", "gaddi", "bunch", "judi"],
            "pcs": ["", "", "piece", "pc"]}[unit]
    return f"{num_word(n, rng)} {rng.choice(word)}".strip()


QTY_CHOICES = {
    "kg": [1, 1, 2, 2, 3, 5, 10, 0.25, 0.5, 0.5, 0.75, 1.25, 1.5, 1.75, 2.5, 0.1, 0.2, 0.05],
    "l": [1, 1, 2, 3, 5, 0.5, 0.5, 1.5, 0.25],
    "pcs": [1, 1, 2, 2, 3, 4, 5, 6, 10, 12],
    "packet": [1, 2, 2, 3, 4, 5, 6, 10, 12],
    "bunch": [1, 1, 2, 3],
}
SMALL_KG = {"jeera", "haldi", "mirch_powder", "tea", "garlic", "ginger", "green_chilli"}


def sample_qty(sku, rng):
    unit = CATALOG[sku][1]
    if sku in ("eggs",) and rng.random() < 0.4:
        return rng.choice([6, 12, 24, 30])
    if sku == "banana" and rng.random() < 0.4:
        return rng.choice([6, 12, 24])
    choices = QTY_CHOICES[unit]
    if sku in SMALL_KG:
        choices = [0.05, 0.1, 0.1, 0.2, 0.25, 0.25, 0.5, 1]
    return rng.choice(choices)


NULL_QTY_PHRASES = ["thoda {a}", "{a}", "kuch {a}", "{m} rupay ka {a}", "{m} ka {a}", "{a} {m} rupay ka", "{m} rs ki {a}",
                    "{a} bhi"]


def render_item(sku, qty, rng):
    alias = rng.choice(ALIASES[sku])
    unit = CATALOG[sku][1]
    if qty is None:
        if any(ch.isdigit() for ch in alias):  # e.g. "2L coke": only an unquantified mention is unambiguous
            return f"{alias} bhi"
        return rng.choice(NULL_QTY_PHRASES).format(a=alias, m=rng.choice([10, 20, 30, 50, 100]))
    if unit in ("kg", "l"):
        qs = render_mass(qty, unit, rng)
    else:
        qs = render_count(qty, sku, unit, rng)
    # pack x size: total qty expressed as count x pack size
    if unit in ("kg", "l") and rng.random() < 0.15:
        packs = [(0.25, "250 gram" if unit == "kg" else "250 ml"), (0.5, "500 gram" if unit == "kg" else "500 ml"),
                 (0.5, "aadha kilo" if unit == "kg" else "aadha litre"), (1, "1 kilo" if unit == "kg" else "1 litre")]
        opts = [(size, txt) for size, txt in packs if qty / size == int(qty / size) and 2 <= qty / size <= 8]
        if opts:
            size, txt = rng.choice(opts)
            n = int(qty / size)
            return rng.choice([f"{num_word(n, rng)} packet {alias} {txt} wale", f"{txt} {alias} x {n}", f"{n} x {txt} {alias}",
                               f"{alias} {n} packet ({txt})", f"{num_word(n, rng)} packet {txt} wala {alias}"])
    return rng.choice([f"{qs} {alias}", f"{alias} {qs}", f"{alias} - {qs}", f"{qs} {alias}"])


# ---------------------------------------------------------------- frames
GREET = ["", "", "", "bhaiya ", "bhaiya ", "bhai ", "namaste ", "hello ", "hi ", "uncle ", "bhaiyaji ", "sir ", "भैया ", "dada ", "anna "]
JOIN = [", ", ", ", " aur ", " aur ", " n ", " + ", "\n", " , ", " and ", " और ", " ani ", " aar "]
FULFIL = {
    "home": ["bhej dena", "bhej do", "bhejna", "ghar pe bhej do", "deliver kar dena", "send kar do", "please deliver",
             "bhijwa dena", "pathva", "mokaljo", "भेज दो", "ghar bhej dena", "bhijwa do", "ghar pe de jana",
             "ghar pe pahucha dena", "bhejna"],
    "pickup": ["aake le jaunga", "main le jaungi", "pickup karunga", "will collect", "nikal ke rakhna, aa raha hu",
               "pack karke rakh do le lunga", "aake leti hu", "aa kar le lunga", "khud aaunga lene"],
}
WHEN = {
    "asap": ["jaldi", "abhi", "urgent", "turant", "jaldi please", "fatafat", "asap"],
    "today": ["shaam ko", "aaj shaam tak", "raat tak", "aaj dopahar ko", "evening mein", "शाम को"],
    "tomorrow": ["kal subah", "kal", "kal tak", "tomorrow morning", "kal dopahar", "कल सुबह"],
}
PAY = {
    "cash": ["cash dunga", "cash on delivery", "paise cash mein", "nakad", "cash milega", "500 ka note dunga", "chutta rakhna",
             "2000 ka note hai", "chutta de dena"],
    "upi": ["gpay karunga", "phonepe kar dunga", "paytm se", "UPI se pay karunga", "online payment karungi", "scanner bhejo gpay karta hu", "QR bhej do",
            "scanner pe kar dunga"],
    "udhaar": ["udhaar likh lo", "khate mein likh lena", "hisaab mein jod do", "baad mein dunga, likh lo", "udhaar pe",
               "khate mein likh lo", "mahine ke end mein dunga"],
}
NAMES = ["Ramesh", "Sunita", "Priya", "Anil", "Verma ji", "Kavita", "Rahul", "Meena aunty", "Imran", "Joseph", "Lakshmi",
         "Gupta ji", "Pooja", "Suresh", "Farah", "Deepak", "Neha", "Mohan", "Anjali", "Sharma ji", "Ritu", "Babloo"]
NAME_FRAMES = ["- {n}", "{n} here.", "{n} bol raha hu,", "main {n},", "this is {n}.", "({n})", "{n} bol rahi hu,"]
DISTRACTORS = ["flat {f} mein", "mera number {p}", "room {r} se", "pichli baar {k} kilo liya tha", "rate {x} hai na?",
               "pichla hisaab {x} ka baaki hai", "{g} log aa rahe hain", "B-{f}", "gate number {r}", "kal {k} wala bill dekh lena"]


def distractor(rng):
    return rng.choice(DISTRACTORS).format(f=rng.randint(101, 904), p="9" + "".join(rng.choice("0123456789") for _ in range(9)),
                                          r=rng.randint(1, 40), k=rng.choice([2, 3, 5, 10]), x=rng.choice([45, 60, 120, 450, 1200]),
                                          g=rng.choice([4, 6, 10]))


def gold(action="new_order", items=(), unmatched=(), name=None, fulfil=None, when=None, pay=None):
    return {"action": action, "items": [{"sku": s, "qty": q} for s, q in items], "unmatched": list(unmatched),
            "customer_name": name, "fulfilment": fulfil, "when": when, "payment": pay}


def maybe_meta(rng, p_each=0.22):
    """Each of name/fulfilment/when/payment present with prob p_each (so ~65-75% null per field)."""
    name = rng.choice(NAMES) if rng.random() < p_each * 0.7 else None
    fulfil = rng.choice(["home", "home", "pickup"]) if rng.random() < p_each * 1.6 else None
    when = rng.choice(list(WHEN)) if rng.random() < p_each else None
    pay = rng.choice(list(PAY)) if rng.random() < p_each else None
    return name, fulfil, when, pay


def meta_text(name, fulfil, when, pay, rng):
    parts = []
    if when:
        parts.append(rng.choice(WHEN[when]))
    if fulfil:
        parts.append(rng.choice(FULFIL[fulfil]))
    if pay:
        parts.append(rng.choice(PAY[pay]))
    rng.shuffle(parts)
    return parts


def gen_new_order(rng):
    k = rng.choice([1, 1, 2, 2, 3, 3, 4, 5, 6, 8])
    skus = rng.sample(list(CATALOG), k)
    items = []
    for s in skus:
        q = None if rng.random() < 0.12 else sample_qty(s, rng)
        items.append((s, q))
    unmatched = rng.sample(UNMATCHED, 1) if rng.random() < 0.1 else []
    name, fulfil, when, pay = maybe_meta(rng)

    pieces = [render_item(s, q, rng) for s, q in items]
    # self-correction on one item
    if items and rng.random() < 0.12:
        i = rng.randrange(len(items))
        s, q = items[i]
        if q is not None and q >= 1 and float(q).is_integer():
            wrong = int(q) + rng.choice([1, 2, 3])
            alias = rng.choice(ALIASES[s])
            unit = CATALOG[s][1]
            uw = {"kg": "kilo", "l": "litre"}.get(unit, "")
            pieces[i] = rng.choice([f"{alias} {wrong} {uw}... nahi nahi {int(q)} {uw}", f"{wrong} nahi {int(q)} {uw} {alias}",
                                    f"{alias} {wrong} {uw} sorry {int(q)} {uw} hi", f"{alias} {num_word(wrong, rng)} {uw}, nahi {num_word(int(q), rng)} {uw}",
                                    f"{alias} {wrong} {uw} - galti se likha, {int(q)} {uw}"]).replace("  ", " ")
    for u in unmatched:
        pieces.insert(rng.randrange(len(pieces) + 1), rng.choice([f"1 {u}", f"{u}", f"2 {u}", f"{u} bhi"]))
    body = pieces[0] + "".join(rng.choice(JOIN) + p for p in pieces[1:])
    tail = meta_text(name, fulfil, when, pay, rng)
    msg = rng.choice(GREET) + body
    if tail:
        msg += rng.choice([", ", " ", ". ", "\n"]) + ", ".join(tail)
    if rng.random() < 0.18:
        d = distractor(rng)
        msg = d + ", " + msg if rng.random() < 0.5 else msg + ", " + d
    if name:
        nf = rng.choice(NAME_FRAMES).format(n=name)
        msg = (nf + " " + msg) if not nf.startswith("-") else (msg + " " + nf)
    return msg, gold("new_order", items, unmatched, name, fulfil, when, pay)


ADD_FRAMES = ["order mein {x} aur add kar do", "{x} bhi daal dena", "aur haan {x} bhi", "usme {x} jod do", "{x} bhi bhejna saath mein",
              "pehle wale order mein {x} add karo", "ek cheez bhool gaya, {x} bhi", "same order mein {x} plus kar do"]
REMOVE_FRAMES = ["{a} mat bhejna", "{a} cancel kar do", "{a} hata do order se", "{a} nahi chahiye ab", "order se {a} nikaal do",
                 "{a} rehne do"]
PAST_REF_UPDATE = ["kal {o} bola tha na {a}, {n} hi dena", "abhi jo order bheja usme {a} {n} kar dena",
                   "phone pe {a} {o} bola tha, usko {n} kar do", "subah wale order mein {a} {n} kar do",
                   "{a} {o} likhwaya tha, {n} kar dijiye", "order mein {a} {o} likha hai, {n} chahiye", "{a} {o} mangwaya tha na, {n} bhejna"]
UPDATE_FRAMES = ["{a} {o} ki jagah {n} kar do", "{a} {o} se {n} kar do", "{a} {n} kar dena {o} nahi", "{a} ko {n} kar do",
                 "{a} {o} bola tha, {n} bhej do"]
CANCEL = ["pura order cancel kar do", "order cancel karna hai", "aaj ka order cancel bhaiya", "rehne do, order mat bhejna",
          "order cancel please", "mera order cancel kar do, plan change ho gaya", "cancel the order", "ऑर्डर कैंसिल कर दो"]
NOT_ORDER = ["dukaan kitne baje khulti hai?", "{a} ka rate kya hai?", "{a} hai kya stock mein?", "kal wala {a} kharab tha",
             "thank you bhaiya mil gaya", "hisaab kitna hua?", "GPay pe {m} bhej diya hai", "delivery boy kab aayega?",
             "happy holi bhaiya", "aaj dukaan band hai kya?", "kya aap sunday ko khule ho?", "{a} kitne ka hai?",
             "pichla bill bhej do", "paise bhej diye check karo", "good morning 🙏", "{a} ka naya stock kab aayega?",
             "kal {a} mein keede the", "galat {a} aa gaya", "QR code bhejo", "aapka UPI number kya hai?", "ok thik hai",
             "{a} wapas karna hai", "बिल कितना हुआ?"]


def gen_add(rng):
    items = [(s, sample_qty(s, rng) if rng.random() > 0.1 else None) for s in rng.sample(list(CATALOG), rng.choice([1, 1, 2]))]
    x = " aur ".join(render_item(s, q, rng) for s, q in items)
    return rng.choice(GREET) + rng.choice(ADD_FRAMES).format(x=x), gold("add_items", items)


def gen_remove(rng):
    skus = rng.sample(list(CATALOG), rng.choice([1, 1, 2]))
    a = " aur ".join(rng.choice(ALIASES[s]) for s in skus)
    return rng.choice(GREET) + rng.choice(REMOVE_FRAMES).format(a=a), gold("remove_items", [(s, None) for s in skus])


def gen_update(rng):
    s = rng.choice(list(CATALOG))
    unit = CATALOG[s][1]
    o, n = rng.sample([1, 2, 3, 4, 5, 6, 10], 2)
    uw = {"kg": " kilo", "l": " litre"}.get(unit, "")
    frames = UPDATE_FRAMES + PAST_REF_UPDATE
    msg = rng.choice(GREET) + rng.choice(frames).format(a=rng.choice(ALIASES[s]), o=f"{num_word(o, rng)}{uw}", n=f"{num_word(n, rng)}{uw}")
    fulfil = "home" if msg.rstrip().endswith("bhejna") else None
    return msg, gold("update_items", [(s, n)], fulfil=fulfil)


def gen_cancel(rng):
    return rng.choice(GREET) + rng.choice(CANCEL), gold("cancel_order")


def gen_not_order(rng):
    s = rng.choice(list(CATALOG))
    return (rng.choice(GREET) + rng.choice(NOT_ORDER).format(a=rng.choice(ALIASES[s]), m=rng.choice([230, 450, 820, 1200])),
            gold("not_an_order"))


def gen_unmatched_only(rng):
    us = rng.sample(UNMATCHED, rng.choice([1, 2]))
    return rng.choice(GREET) + " aur ".join(rng.choice([f"1 {u}", f"2 {u}", u]) for u in us) + rng.choice(["", " bhej do", " chahiye"]), \
        None  # fill below


def gen_contrast_pair(rng):
    """Same basket as new_order and as add_items (teaches the difference)."""
    items = [(s, sample_qty(s, rng)) for s in rng.sample(list(CATALOG), rng.choice([1, 2]))]
    x = " aur ".join(render_item(s, q, rng) for s, q in items)
    g = rng.choice(GREET)
    return [(g + x + rng.choice(["", " chahiye", " de do"]), gold("new_order", items)),
            (g + rng.choice(ADD_FRAMES).format(x=x), gold("add_items", items))]


MIX = [(gen_new_order, 0.55), (gen_add, 0.07), (gen_remove, 0.05), (gen_update, 0.05), (gen_cancel, 0.04),
       (gen_not_order, 0.14), ("unmatched", 0.03), ("contrast", 0.07)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    validator = jsonschema.Draft202012Validator(SCHEMA)
    test_texts = [json.loads(l)["text"].lower() for f in ("eval/testset.jsonl", "eval/testset_v2.jsonl") for l in open(ROOT / f)]

    rows, seen, dropped = [], set(), 0
    fns, weights = zip(*MIX)
    while len(rows) < a.n:
        f = rng.choices(fns, weights)[0]
        if f == "contrast":
            pairs = gen_contrast_pair(rng)
        elif f == "unmatched":
            msg, _ = gen_unmatched_only(rng)
            us = [u for u in UNMATCHED if u in msg]
            pairs = [(msg, gold("new_order", [], us, fulfil="home" if "bhej do" in msg else None))]
        else:
            pairs = [f(rng)]
        for msg, g in pairs:
            msg = " ".join(msg.split(" ")).strip()
            key = msg.lower()
            if key in seen:
                continue
            if any(SequenceMatcher(None, key, t).ratio() > 0.9 for t in test_texts if abs(len(t) - len(key)) < 15):
                dropped += 1
                continue
            validator.validate(g)
            seen.add(key)
            rows.append({"prompt": msg, "completion": json.dumps(g, ensure_ascii=False)})
    out = ROOT / "data/synth" / f"synth_{a.seed}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for r in rows[: a.n]:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {min(len(rows), a.n)} rows -> {out} (dropped {dropped} near-dupes of test set)")
    for r in rng.sample(rows, 8):
        print("-", r["prompt"].replace("\n", " / "), "=>", r["completion"][:160])


if __name__ == "__main__":
    main()
