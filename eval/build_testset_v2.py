"""Blind test set v2 — written and frozen BEFORE the v2 generator rules exist.

NEVER use for training, generator design, or prompt tuning. Its sha256 is recorded in eval/FROZEN.md.
Run: uv run python eval/build_testset_v2.py -> eval/testset_v2.jsonl
"""

import json
from collections import Counter
from pathlib import Path

from build_testset import G

HOME, PICK = "home", "pickup"

CASES = [
    # ---- basic
    ("basic", "3 kg aata aur 2 kg chawal chahiye", G([("atta", 3), ("rice_regular", 2)])),
    ("basic", "send 1 kg besan and 2 packets maggi pls", G([("besan", 1), ("maggi", 2)], fulfilment=HOME)),
    ("basic", "need 6 eggs, 2 bread, 1 litre milk", G([("eggs", 6), ("bread", 2), ("milk", 1)])),
    ("basic", "5 kg rice basmati, 1 kg sugar, 1 kg salt", G([("rice_basmati", 5), ("sugar", 1), ("salt", 1)])),
    ("basic", "1 litre sunflower oil aur 1 kg toor dal", G([("sunflower_oil", 1), ("toor_dal", 1)])),
    ("basic", "2 kg onion, 2 kg potato. will come and collect", G([("onion", 2), ("potato", 2)], fulfilment=PICK)),
    ("basic", "4 bathing soap aur 2 toothpaste", G([("soap_bath", 4), ("toothpaste", 2)])),
    ("basic", "10 parle g packet", G([("biscuit_parle_g", 10)])),

    # ---- alias
    ("alias", "bhaiya shakkar 2 kilo aur gehu ka aata 10 kilo", G([("sugar", 2), ("atta", 10)])),
    ("alias", "rawa 1 kilo, pohe 1 kilo", G([("suji", 1), ("poha", 1)])),
    ("alias", "kaanda 3 kilo batata 3 kilo", G([("onion", 3), ("potato", 3)])),
    ("alias", "ek double roti aur 4 ande", G([("bread", 1), ("eggs", 4)])),
    ("alias", "colgate 1 aur lifebuoy 2", G([("toothpaste", 1), ("soap_bath", 2)])),
    ("alias", "vim bar 3, surf 1 kilo", G([("dishwash_bar", 3), ("detergent_powder", 1)])),
    ("alias", "moong ki daal 2 kilo, malka masoor 1 kilo", G([("moong_dal", 2), ("masoor_dal", 1)])),
    ("alias", "dahi 1 kilo aur 500 gram panir", G([("curd", 1), ("paneer", 0.5)])),
    ("alias", "bisleri 12 bottle", G([("water_bottle_1l", 12)])),
    ("alias", "zeera 200 gm, haldi 100 gm", G([("jeera", 0.2), ("haldi", 0.1)])),
    ("alias", "tata tea 250 gram aur namak 1 kilo", G([("tea", 0.25), ("salt", 1)])),
    ("alias", "2 kilo lahsun aur adrak 500 gm", G([("garlic", 2), ("ginger", 0.5)])),

    # ---- units
    ("units", "sawa kilo pyaaz", G([("onion", 1.25)])),
    ("units", "dhaai kilo chini", G([("sugar", 2.5)])),
    ("units", "paune do kilo aloo", G([("potato", 1.75)])),
    ("units", "aadha darjan kele", G([("banana", 6)])),
    ("units", "paav kilo adrak aur paav kilo lehsun", G([("ginger", 0.25), ("garlic", 0.25)])),
    ("units", "2 tray ande", G([("eggs", 60)])),
    ("units", "4 packet doodh 500 ml wale", G([("milk", 2)])),
    ("units", "3 packet 250 gram wali chai patti", G([("tea", 0.75)])),
    ("units", "1 kilo 500 gram besan", G([("besan", 1.5)])),
    ("units", "250ml sarson tel x 4", G([("mustard_oil", 1)])),
    ("units", "dedh litre doodh", G([("milk", 1.5)])),

    # ---- numerals: number words across languages
    ("numerals", "do kilo aloo aur teen kilo pyaaz", G([("potato", 2), ("onion", 3)])),
    ("numerals", "do packet maggi de do", G([("maggi", 2)])),
    ("numerals", "paanch kilo aata bhej do", G([("atta", 5)], fulfilment=HOME)),
    ("numerals", "moonu kilo arisi, oru kilo sakkarai", G([("rice_regular", 3), ("sugar", 1)])),
    ("numerals", "tinte dim aar ekta pauruti", G([("eggs", 3), ("bread", 1)])),
    ("numerals", "don kilo kanda ani ek kilo tomato", G([("onion", 2), ("tomato", 1)])),
    ("numerals", "be kilo khand ane tran kilo ghau no lot", G([("sugar", 2), ("atta", 3)])),
    ("numerals", "rendu packet maggi", G([("maggi", 2)])),
    ("numerals", "char darjan ande", G([("eggs", 48)])),
    ("numerals", "das packet parle g aur chhe sabun", G([("biscuit_parle_g", 10), ("soap_bath", 6)])),

    # ---- boundary: in-message correction (new_order) vs change to an earlier order (update_items)
    ("boundary", "2 kilo cheeni... nahi 3 kilo", G([("sugar", 3)])),
    ("boundary", "aata 5 kilo, sorry 4 kilo hi", G([("atta", 4)])),
    ("boundary", "subah 3 kilo aata bola tha, 2 hi bhejna", G([("atta", 2)], action="update_items", fulfilment=HOME)),
    ("boundary", "jo order kiya tha usme doodh 2 litre kar do", G([("milk", 2)], action="update_items")),
    ("boundary", "maine 6 ande mangaye the, 12 kar do", G([("eggs", 12)], action="update_items")),
    ("boundary", "pyaaz 2 kilo, nahi nahi 1 kilo, aur 1 kilo tamatar", G([("onion", 1), ("tomato", 1)])),
    ("boundary", "pichle mahine 10 kilo chawal liya tha, is baar 5 kilo chahiye", G([("rice_regular", 5)])),

    # ---- distractor
    ("distractor", "flat C-1204, 2 kilo aata aur 1 kilo dal", G([("atta", 2), ("toor_dal", 1)])),
    ("distractor", "1 kilo ghee kitne ka hai? 680? theek hai 1 kilo de do", G([("ghee", 1)])),
    ("distractor", "mera beta 12 saal ka hai usko 2 maggi bhej do", G([("maggi", 2)], fulfilment=HOME)),
    ("distractor", "9822012345 pe call karna, 3 kilo pyaaz", G([("onion", 3)])),
    ("distractor", "kal 200 ka saaman liya tha, is baar 1 litre doodh aur 1 bread", G([("milk", 1), ("bread", 1)])),
    ("distractor", "2 log ke liye 1 kilo paneer chahiye", G([("paneer", 1)])),
    ("distractor", "1 kilo masoor, 1 kilo moong — 2 kilo nahi sirf 1-1 kilo", G([("masoor_dal", 1), ("moong_dal", 1)])),
    ("distractor", "5 log hain, chicken nahi chahiye, bas 1 kilo paneer", G([("paneer", 1)])),

    # ---- null_trap
    ("null_trap", "thodi hari mirch aur dhaniya", G([("green_chilli", None), ("coriander", None)])),
    ("null_trap", "20 rupay ka adrak", G([("ginger", None)])),
    ("null_trap", "sugar bhej do", G([("sugar", None)], fulfilment=HOME)),
    ("null_trap", "100 ka paneer, 2 bread", G([("paneer", None), ("bread", 2)])),
    ("null_trap", "nimbu chahiye", G([("lemon", None)])),
    ("null_trap", "1 kilo aloo", G([("potato", 1)])),
    ("null_trap", "maggi aur parle g", G([("maggi", None), ("biscuit_parle_g", None)])),

    # ---- cues: implied delivery / pickup / payment / timing
    ("cues", "2 kilo aata bhijwa do", G([("atta", 2)], fulfilment=HOME)),
    ("cues", "1 kilo dal ghar pe chahiye", G([("toor_dal", 1)], fulfilment=HOME)),
    ("cues", "1 kilo chini, aa kar le lunga", G([("sugar", 1)], fulfilment=PICK)),
    ("cues", "2 bread, chutta nahi hai 500 ka note dunga", G([("bread", 2)], payment="cash")),
    ("cues", "1 kilo ghee, scanner bhej do pay karta hu", G([("ghee", 1)], payment="upi")),
    ("cues", "3 maggi khate mein likh lo", G([("maggi", 3)], payment="udhaar")),
    ("cues", "1 litre doodh raat ko bhejna", G([("milk", 1)], fulfilment=HOME, when="today")),
    ("cues", "kal subah 6 ande", G([("eggs", 6)], when="tomorrow")),
    ("cues", "abhi ke abhi 1 bread", G([("bread", 1)], when="asap")),
    ("cues", "1 kilo besan, phonepe karungi", G([("besan", 1)], payment="upi")),

    # ---- not_order
    ("not_order", "kitne baje band karte ho?", G(action="not_an_order")),
    ("not_order", "paneer fresh hai aaj?", G(action="not_an_order")),
    ("not_order", "doodh mein se smell aa rahi thi", G(action="not_an_order")),
    ("not_order", "ok bhaiya 👍", G(action="not_an_order")),
    ("not_order", "PhonePe pe 230 bhej diye", G(action="not_an_order")),
    ("not_order", "aapka QR code bhejo", G(action="not_an_order")),
    ("not_order", "chini ka rate badh gaya kya?", G(action="not_an_order")),

    # ---- modify
    ("modify", "order mein 1 kilo tamatar bhi jod do", G([("tomato", 1)], action="add_items")),
    ("modify", "pehle wale order se maggi hata do", G([("maggi", None)], action="remove_items")),
    ("modify", "mera order cancel kar dijiye", G(action="cancel_order")),
    ("modify", "usme 2 soap aur add karo", G([("soap_bath", 2)], action="add_items")),
    ("modify", "paneer mat bhejna ab", G([("paneer", None)], action="remove_items")),
    ("modify", "chawal 5 ki jagah 10 kilo kar do", G([("rice_regular", 10)], action="update_items")),

    # ---- script
    ("script", "भैया 1 किलो दाल और 2 किलो आलू", G([("toor_dal", 1), ("potato", 2)])),
    ("script", "दो पैकेट मैगी भेज दीजिए", G([("maggi", 2)], fulfilment=HOME)),
    ("script", "5 किलो आटा, उधार में लिख लेना", G([("atta", 5)], payment="udhaar")),
    ("script", "ऑर्डर कैंसिल कर दो", G(action="cancel_order")),
    ("script", "आधा किलो जीरा और 1 किलो हल्दी", G([("jeera", 0.5), ("haldi", 1)])),
    ("script", "ek kilo ata ar duto pauruti pathiye din", G([("atta", 1), ("bread", 2)], fulfilment=HOME)),
    ("script", "oru litre paal venum", G([("milk", 1)])),

    # ---- unmatched
    ("unmatched", "1 horlicks aur 2 bread", G([("bread", 2)], unmatched=["horlicks"])),
    ("unmatched", "500 gram badam", G(unmatched=["badam"])),
    ("unmatched", "1 kilo chini aur 1 jam", G([("sugar", 1)], unmatched=["jam"])),
    ("unmatched", "agarbatti 2 packet aur machis 2", G([("matchbox", 2)], unmatched=["agarbatti"])),

    # ---- messy
    ("messy", "Neha here, B-12. 2kg atta 1kg chinni 6 eggs. deliver by evening. gpay",
     G([("atta", 2), ("sugar", 1), ("eggs", 6)], customer_name="Neha", fulfilment=HOME, when="today", payment="upi")),
    ("messy", "bhaiyaaa jaldiii 1 litre doodh 1 bread 2 maggi bhejoooo",
     G([("milk", 1), ("bread", 1), ("maggi", 2)], fulfilment=HOME, when="asap")),
    ("messy", "haan to woh, aata 5 kilo, aur haan cheeni bhi 2 kilo, aur woh nahane wala sabun 2, bas. kal tak chalega",
     G([("atta", 5), ("sugar", 2), ("soap_bath", 2)], when="tomorrow")),
    ("messy", "Imran bhai bol raha hu, 1 kilo paneer 2 kilo pyaaz, aake le jaunga 10 min mein, cash dunga",
     G([("paneer", 1), ("onion", 2)], customer_name="Imran bhai", fulfilment=PICK, when="asap", payment="cash")),
    ("messy", "2kg aloo2kg pyaj1kg tamatar plz",
     G([("potato", 2), ("onion", 2), ("tomato", 1)])),
]


def main():
    out = Path(__file__).with_name("testset_v2.jsonl")
    with out.open("w") as f:
        for i, (bucket, text, gold) in enumerate(CASES):
            f.write(json.dumps({"id": f"b{i:03d}", "bucket": bucket, "text": text, "gold": gold}, ensure_ascii=False) + "\n")
    print(len(CASES), "cases ->", out)
    print(dict(Counter(b for b, _, _ in CASES)))


if __name__ == "__main__":
    main()
