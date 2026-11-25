"""Hand-written pristine test set. NEVER use these rows for training or prompt tuning.

Each case: (bucket, message, gold). gold is built with G() which fills null defaults.
Run: uv run python eval/build_testset.py  -> eval/testset.jsonl
"""

import json
from pathlib import Path


def G(items=(), action="new_order", unmatched=(), customer_name=None, fulfilment=None, when=None, payment=None):
    return {
        "action": action,
        "items": [{"sku": s, "qty": q} for s, q in items],
        "unmatched": list(unmatched),
        "customer_name": customer_name,
        "fulfilment": fulfilment,
        "when": when,
        "payment": payment,
    }


HOME, PICK = "home", "pickup"

CASES = [
    # ---- basic: clear orders, mostly English/simple Hinglish
    ("basic", "2 kg atta, 1 kg sugar aur 1 litre mustard oil bhej dena",
     G([("atta", 2), ("sugar", 1), ("mustard_oil", 1)], fulfilment=HOME)),
    ("basic", "Please send 5 maggi, 2 parle g and 1 bread",
     G([("maggi", 5), ("biscuit_parle_g", 2), ("bread", 1)], fulfilment=HOME)),
    ("basic", "1 kg onion 2 kg potato half kg tomato",
     G([("onion", 1), ("potato", 2), ("tomato", 0.5)])),
    ("basic", "12 eggs and 1 litre milk, will pick up in 10 mins",
     G([("eggs", 12), ("milk", 1)], fulfilment=PICK, when="asap")),
    ("basic", "toor dal 2 kg, moong dal 1 kg, basmati rice 5 kg. Payment UPI se karunga",
     G([("toor_dal", 2), ("moong_dal", 1), ("rice_basmati", 5)], payment="upi")),
    ("basic", "Sharma ji here. 1 kg ghee, 2 kg besan please",
     G([("ghee", 1), ("besan", 2)], customer_name="Sharma ji")),
    ("basic", "3 soap, 1 toothpaste, 1 kg detergent",
     G([("soap_bath", 3), ("toothpaste", 1), ("detergent_powder", 1)])),
    ("basic", "2 bottle cold drink 2 litre wali aur 6 paani ki bottle",
     G([("cold_drink_2l", 2), ("water_bottle_1l", 6)])),
    ("basic", "1 kg poha and 1 kg suji, I'll collect in the evening",
     G([("poha", 1), ("suji", 1)], fulfilment=PICK, when="today")),

    # ---- alias: Hindi/Hinglish product names
    ("alias", "bhaiya 5 kilo aata, 2 kilo cheeni, 1 kilo arhar daal",
     G([("atta", 5), ("sugar", 2), ("toor_dal", 1)])),
    ("alias", "aloo 3 kilo pyaaz 2 kilo tamatar 1 kilo",
     G([("potato", 3), ("onion", 2), ("tomato", 1)])),
    ("alias", "ek kilo sarson ka tel aur 500 gram desi ghee",
     G([("mustard_oil", 1), ("ghee", 0.5)])),
    ("alias", "lehsun 250 gm adrak 250 gm hari mirch 100 gm",
     G([("garlic", 0.25), ("ginger", 0.25), ("green_chilli", 0.1)])),
    ("alias", "dhaniya 2 gaddi, nimbu 6",
     G([("coriander", 2), ("lemon", 6)])),
    ("alias", "haldi 200 gram, lal mirch powder 200 gram, jeera 100 gram",
     G([("haldi", 0.2), ("mirch_powder", 0.2), ("jeera", 0.1)])),
    ("alias", "1 kilo sooji aur 2 kilo maida",
     G([("suji", 1), ("maida", 2)])),
    ("alias", "doodh 2 litre, dahi aadha kilo, paneer 250 gram",
     G([("milk", 2), ("curd", 0.5), ("paneer", 0.25)])),
    ("alias", "chai patti 500 gram aur 1 kilo chini",
     G([("tea", 0.5), ("sugar", 1)])),
    ("alias", "6 kele aur ek darjan ande",
     G([("banana", 6), ("eggs", 12)])),
    ("alias", "1 kilo chane ki daal aur 1 kilo masoor",
     G([("chana_dal", 1), ("masoor_dal", 1)])),
    ("alias", "2 kilo chawal normal wala, basmati nahi",
     G([("rice_regular", 2)])),
    ("alias", "bartan dhone wala sabun 2 aur nahane wala 3",
     G([("dishwash_bar", 2), ("soap_bath", 3)])),
    ("alias", "machis 2 aur 4 mombatti, light gayi hai",
     G([("matchbox", 2), ("candle", 4)])),
    ("alias", "namak 1 packet 1 kilo wala aur surf 500 gram",
     G([("salt", 1), ("detergent_powder", 0.5)])),

    # ---- units: fractions, conversions, distributive quantities
    ("units", "paav kilo jeera", G([("jeera", 0.25)])),
    ("units", "dhai kilo aata", G([("atta", 2.5)])),
    ("units", "dedh kilo chini aur sawa kilo besan", G([("sugar", 1.5), ("besan", 1.25)])),
    ("units", "aadha litre doodh", G([("milk", 0.5)])),
    ("units", "750 gram paneer", G([("paneer", 0.75)])),
    ("units", "2 darjan kele", G([("banana", 24)])),
    ("units", "1 tray anda bhej do", G([("eggs", 30)], fulfilment=HOME)),
    ("units", "teen paav tamatar", G([("tomato", 0.75)])),
    ("units", "100 gm haldi 50 gm jeera", G([("haldi", 0.1), ("jeera", 0.05)])),
    ("units", "500ml sunflower oil x 2", G([("sunflower_oil", 1)])),
    ("units", "2 packet doodh, aadha aadha litre wale", G([("milk", 1)])),
    ("units", "aloo, pyaaz, tamatar sab 1-1 kilo", G([("potato", 1), ("onion", 1), ("tomato", 1)])),
    ("units", "1.5 kg pyaaz aur 1 kg 200 gm aloo", G([("onion", 1.5), ("potato", 1.2)])),

    # ---- distractor: past orders, prices, phone/flat numbers, self-corrections
    ("distractor", "pichli baar 5 kilo aata liya tha, is baar 10 kilo bhejna",
     G([("atta", 10)], fulfilment=HOME)),
    ("distractor", "cheeni 45 rupay kilo hai na? 3 kilo de do",
     G([("sugar", 3)])),
    ("distractor", "mera number 9876543210, 2 kilo aloo bhej do flat 302 mein",
     G([("potato", 2)], fulfilment=HOME)),
    ("distractor", "4 log aa rahe hain khane pe, 2 kilo chawal aur 1 kilo dal",
     G([("rice_regular", 2), ("toor_dal", 1)])),
    ("distractor", "500 ka note dunga, 1 kilo ghee aur 2 kilo maida",
     G([("ghee", 1), ("maida", 2)], payment="cash")),
    ("distractor", "maggi 10... nahi nahi 12 bhejo",
     G([("maggi", 12)], fulfilment=HOME)),
    ("distractor", "kal 3 baje tak 2 litre doodh chahiye",
     G([("milk", 2)], when="tomorrow")),
    ("distractor", "purana hisaab baad mein karenge, 1 kilo sugar aur 2 bread udhaar mein likh do",
     G([("sugar", 1), ("bread", 2)], payment="udhaar")),
    ("distractor", "atta 5kg (10kg wala bag nahi chahiye)",
     G([("atta", 5)])),
    ("distractor", "biwi ne 3 kilo pyaaz bola tha par 2 kilo hi bhejna",
     G([("onion", 2)], fulfilment=HOME)),
    ("distractor", "room 12 se bol raha hu, 2 eggs 1 bread",
     G([("eggs", 2), ("bread", 1)])),
    ("distractor", "1 kilo besan 60 rs wala aur 2 kilo poha",
     G([("besan", 1), ("poha", 2)])),
    ("distractor", "parso 3 kilo aloo liye the sab sad gaye. aaj 2 kilo fresh wale bhejna shaam ko",
     G([("potato", 2)], fulfilment=HOME, when="today")),

    # ---- null_trap: missing qty / missing fields; must not hallucinate
    ("null_trap", "thoda aata bhej do", G([("atta", None)], fulfilment=HOME)),
    ("null_trap", "dhaniya 10 rupay ka", G([("coriander", None)])),
    ("null_trap", "doodh aur bread bhej do", G([("milk", None), ("bread", None)], fulfilment=HOME)),
    ("null_trap", "50 rupay ki hari mirch", G([("green_chilli", None)])),
    ("null_trap", "kuch ande chahiye", G([("eggs", None)])),
    ("null_trap", "2 kilo atta", G([("atta", 2)])),
    ("null_trap", "maggi bhejo jitni hai", G([("maggi", None)], fulfilment=HOME)),
    ("null_trap", "100 rupay ka paneer aur 1 litre doodh", G([("paneer", None), ("milk", 1)])),
    ("null_trap", "nimbu aur adrak", G([("lemon", None), ("ginger", None)])),
    ("null_trap", "1 kilo chini", G([("sugar", 1)])),

    # ---- not_order: questions, complaints, greetings, payment confirmations
    ("not_order", "bhaiya dukaan kitne baje tak khuli hai?", G(action="not_an_order")),
    ("not_order", "aata ka rate kya hai aaj?", G(action="not_an_order")),
    ("not_order", "kal wala doodh kharab nikla", G(action="not_an_order")),
    ("not_order", "Thank you bhaiya, saman mil gaya", G(action="not_an_order")),
    ("not_order", "hisaab kitna hua mera?", G(action="not_an_order")),
    ("not_order", "kya aapke paas Amul ka paneer hai?", G(action="not_an_order")),
    ("not_order", "Happy Diwali bhaiya 🪔", G(action="not_an_order")),
    ("not_order", "delivery boy abhi tak nahi aaya", G(action="not_an_order")),
    ("not_order", "GPay pe 450 bhej diya hai check kar lo", G(action="not_an_order")),

    # ---- modify: add / remove / update / cancel
    ("modify", "order mein 2 maggi aur add kar do", G([("maggi", 2)], action="add_items")),
    ("modify", "bread cancel kar do baaki sab theek hai", G([("bread", None)], action="remove_items")),
    ("modify", "pura order cancel kar do bhaiya", G(action="cancel_order")),
    ("modify", "aata 5 kilo ki jagah 10 kilo kar do", G([("atta", 10)], action="update_items")),
    ("modify", "aur haan 1 kilo chini bhi daal dena", G([("sugar", 1)], action="add_items")),
    ("modify", "eggs mat bhejna", G([("eggs", None)], action="remove_items")),
    ("modify", "doodh 1 litre se 2 litre kar do", G([("milk", 2)], action="update_items")),
    ("modify", "order cancel, kal naya bhejunga", G(action="cancel_order")),
    ("modify", "tamatar hata do order se", G([("tomato", None)], action="remove_items")),

    # ---- script: Devanagari, mixed script, other Indian languages (romanised)
    ("script", "भैया 2 किलो आटा और 1 किलो चीनी भेज दो",
     G([("atta", 2), ("sugar", 1)], fulfilment=HOME)),
    ("script", "आलू 3 किलो, प्याज़ 2 किलो", G([("potato", 3), ("onion", 2)])),
    ("script", "आधा किलो पनीर और 2 लीटर दूध", G([("paneer", 0.5), ("milk", 2)])),
    ("script", "दुकान कब बंद होगी?", G(action="not_an_order")),
    ("script", "1 दर्जन अंडे, शाम को भेजना", G([("eggs", 12)], fulfilment=HOME, when="today")),
    ("script", "सरसों का तेल 2 लीटर, पेमेंट कैश में", G([("mustard_oil", 2)], payment="cash")),
    ("script", "2 kg आटा aur 1 packet maggi", G([("atta", 2), ("maggi", 1)])),
    ("script", "2 kilo kanda ani 1 kilo batata pathva", G([("onion", 2), ("potato", 1)], fulfilment=HOME)),
    ("script", "ek kilo chini aar duto dim", G([("sugar", 1), ("eggs", 2)])),
    ("script", "rendu kilo arisi venum", G([("rice_regular", 2)])),
    ("script", "2 kilo khand ane 1 kilo daal mokaljo", G([("sugar", 2), ("toor_dal", 1)], fulfilment=HOME)),

    # ---- unmatched: products not in the catalog
    ("unmatched", "2 kilo atta aur 1 bournvita", G([("atta", 2)], unmatched=["bournvita"])),
    ("unmatched", "1 dettol liquid aur 2 soap", G([("soap_bath", 2)], unmatched=["dettol liquid"])),
    ("unmatched", "kurkure 5 packet", G(unmatched=["kurkure"])),
    ("unmatched", "1 kilo kaju aur 1 kilo chini", G([("sugar", 1)], unmatched=["kaju"])),
    ("unmatched", "2 ice cream aur 2 cold drink 2 litre", G([("cold_drink_2l", 2)], unmatched=["ice cream"])),

    # ---- messy: long, typos, voice-note style, many fields at once
    ("messy",
     "bhaiya plz 2kg atta 1kg cheeni 1/2kg chaipatti 1ltr sarso tel 6 ande 2 maggi n 1 nahane ka sabun.. jaldi bhejna, udhaar likh lena - Ramesh",
     G([("atta", 2), ("sugar", 1), ("tea", 0.5), ("mustard_oil", 1), ("eggs", 6), ("maggi", 2), ("soap_bath", 1)],
       customer_name="Ramesh", fulfilment=HOME, when="asap", payment="udhaar")),
    ("messy", "5 kilo aata 2 kilo chinni 1 kilo dal arhar, kal subah bhej dena, cash on delivery",
     G([("atta", 5), ("sugar", 2), ("toor_dal", 1)], fulfilment=HOME, when="tomorrow", payment="cash")),
    ("messy",
     "haan bhaiya woh na ek kaam karo do kilo aloo aur uske saath ek kilo tamatar aur haan dhaniya bhi daal dena ek gaddi bas itna hi",
     G([("potato", 2), ("tomato", 1), ("coriander", 1)])),
    ("messy", "Hi this is Priya from B-204. Please deliver 1L milk, 1 bread and 6 eggs. Will pay via GPay.",
     G([("milk", 1), ("bread", 1), ("eggs", 6)], customer_name="Priya", fulfilment=HOME, payment="upi")),
    ("messy", "atta5kg suger2kg sunflowr oil1l",
     G([("atta", 5), ("sugar", 2), ("sunflower_oil", 1)])),
    ("messy", "Anil bol raha hu. aaj shaam tak 2 kilo moong 1 kilo masoor aur 500gm jeera, aake le jaunga, paytm karunga",
     G([("moong_dal", 2), ("masoor_dal", 1), ("jeera", 0.5)], customer_name="Anil", fulfilment=PICK, when="today", payment="upi")),
    ("messy", "urgent!! 2 doodh packet (1 ltr wale) aur ek bread bhej do, ghar pe guest aaye hain",
     G([("milk", 2), ("bread", 1)], fulfilment=HOME, when="asap")),
]


def main():
    out = Path(__file__).with_name("testset.jsonl")
    with out.open("w") as f:
        for i, (bucket, text, gold) in enumerate(CASES):
            f.write(json.dumps({"id": f"t{i:03d}", "bucket": bucket, "text": text, "gold": gold}, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(CASES), "cases ->", out)
    print(dict(Counter(b for b, _, _ in CASES)))


if __name__ == "__main__":
    main()
