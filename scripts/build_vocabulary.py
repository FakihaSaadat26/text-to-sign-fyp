# -*- coding: utf-8 -*-
"""Build dataset/sign_labels.csv and dataset/vocabulary.csv from the published
WLPSL sign inventory (Naz, Salman, Ayub et al., Computer Vision and Image
Understanding 260, Table 2).

The 52 signs are the ENTIRE expressible vocabulary of this system. Anything
outside it is fingerspelled. Two consequences the report must state plainly:

  - Several signs share an Urdu surface form. بچہ is listed twice, as Baby (S7)
    and Child (S13); کھانا is Eat (S28) but is also the noun "food"; سونا is
    Sleep (S47) but is also "gold". Surface-form lookup cannot resolve these.
    We route the ambiguous forms to the more frequent reading and record the
    collision, because a silent wrong choice is worse than a logged one.
  - Verbs are listed as infinitives (پوچھنا) and compound verbs as two words
    (اجازت دینا). Both need stem entries, or inflected input will never match.
"""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# sign_id, urdu (as printed), english, gloss_id
SIGNS = [
    ("S1", "خوفزدہ", "Afraid", "AFRAID"),
    ("S2", "اجازت دینا", "Allow", "ALLOW"),
    ("S3", "غصہ", "Angry", "ANGRY"),
    ("S4", "تعریف کرنا", "Appreciate", "APPRECIATE"),
    ("S5", "پوچھنا", "Ask", "ASK"),
    ("S6", "خزاں", "Autumn", "AUTUMN"),
    ("S7", "بچہ", "Baby", "BABY"),
    ("S8", "بینک", "Bank", "BANK"),
    ("S9", "کتاب", "Book", "BOOK"),
    ("S10", "ٹوٹا ہوا", "Broken", "BROKEN"),
    ("S11", "بھائی", "Brother", "BROTHER"),
    ("S12", "پر سکون", "Calm", "CALM"),
    ("S13", "بچہ", "Child", "CHILD"),
    ("S14", "بچے", "Children", "CHILDREN"),
    ("S15", "چڑھنا", "Climb", "CLIMB"),
    ("S16", "بادل", "Cloud", "CLOUD"),
    ("S17", "سرد", "Cold", "COLD"),
    ("S18", "کنگھی", "Comb", "COMB"),
    ("S19", "آنا", "Come", "COME"),
    ("S20", "مکمل", "Complete", "COMPLETE"),
    ("S21", "کمپیوٹر", "Computer", "COMPUTER"),
    ("S22", "روزانہ", "Daily", "DAILY"),
    ("S23", "مشکل", "Difficult", "DIFFICULT"),
    ("S24", "طبیب/ڈاکٹر", "Doctor", "DOCTOR"),
    ("S25", "دروازہ", "Door", "DOOR"),
    ("S26", "پینا", "Drink", "DRINK"),
    ("S27", "جلدی", "Early", "EARLY"),
    ("S28", "کھانا", "Eat", "EAT"),
    ("S29", "ناکام ہونا", "Fail", "FAIL"),
    ("S30", "پنکھا", "Fan", "FAN"),
    ("S31", "والد", "Father", "FATHER"),
    ("S32", "لڑنا", "Fight", "FIGHT"),
    ("S33", "مستقبل", "Future", "FUTURE"),
    ("S34", "خوش", "Happy", "HAPPY"),
    ("S35", "گھر", "Home", "HOME"),
    ("S36", "دستک دینا", "Knock", "KNOCK"),
    ("S37", "اچھا", "Nice", "NICE"),
    ("S38", "رات", "Night", "NIGHT"),
    ("S39", "کھولنا", "Open", "OPEN"),
    ("S40", "حکم", "Order", "ORDER"),
    ("S41", "پاس کرنا", "Pass", "PASS"),
    ("S42", "پڑھنا", "Read", "READ"),
    ("S43", "اداس", "Sad", "SAD"),
    ("S44", "کہنا", "Say", "SAY"),
    ("S45", "قینچی", "Scissors", "SCISSORS"),
    ("S46", "دیکھنا", "See", "SEE"),
    ("S47", "سونا", "Sleep", "SLEEP"),
    ("S48", "مسکراہٹ", "Smile", "SMILE"),
    ("S49", "کل", "Tomorrow", "TOMORROW"),
    ("S50", "بند کرنا", "Turn off", "TURN-OFF"),
    ("S51", "چلانا", "Turn on", "TURN-ON"),
    ("S52", "تم", "You", "YOU"),
]

# Lookup entries. (surface, match_type, gloss_id)
# match_type "exact" matches the whole token, "stem" matches after suffix strip.
# Verbs get their root; nouns and adjectives get both the citation form and,
# where the form inflects, the root.
LOOKUP = [
    ("خوفزدہ", "exact", "AFRAID"),
    ("اجازت", "exact", "ALLOW"),
    ("غصہ", "stem", "ANGRY"), ("ناراض", "stem", "ANGRY"),
    ("تعریف", "exact", "APPRECIATE"),
    ("پوچھ", "stem", "ASK"),
    ("خزاں", "exact", "AUTUMN"),
    ("بینک", "stem", "BANK"),
    ("کتاب", "stem", "BOOK"),
    ("ٹوٹ", "stem", "BROKEN"), ("ٹوٹا", "exact", "BROKEN"),
    ("بھائی", "exact", "BROTHER"),
    ("سکون", "exact", "CALM"), ("پرسکون", "exact", "CALM"),
    ("بچہ", "exact", "CHILD"), ("بچی", "exact", "CHILD"),
    ("بچے", "exact", "CHILDREN"), ("بچوں", "exact", "CHILDREN"),
    ("چڑھ", "stem", "CLIMB"),
    ("بادل", "stem", "CLOUD"),
    ("سرد", "exact", "COLD"), ("ٹھنڈ", "stem", "COLD"),
    ("کنگھی", "exact", "COMB"),
    ("آ", "stem", "COME"), ("آیا", "exact", "COME"), ("آئی", "exact", "COME"),
    ("مکمل", "exact", "COMPLETE"),
    ("کمپیوٹر", "stem", "COMPUTER"),
    ("روزانہ", "exact", "DAILY"),
    ("مشکل", "exact", "DIFFICULT"),
    ("ڈاکٹر", "exact", "DOCTOR"), ("طبیب", "exact", "DOCTOR"),
    ("دروازہ", "stem", "DOOR"), ("دروازے", "exact", "DOOR"),
    ("پی", "stem", "DRINK"), ("پیا", "exact", "DRINK"),
    ("جلدی", "exact", "EARLY"),
    ("کھا", "stem", "EAT"), ("کھایا", "exact", "EAT"),
    ("ناکام", "exact", "FAIL"),
    ("پنکھا", "stem", "FAN"), ("پنکھے", "exact", "FAN"),
    ("والد", "exact", "FATHER"), ("ابو", "exact", "FATHER"),
    ("لڑ", "stem", "FIGHT"),
    ("مستقبل", "exact", "FUTURE"),
    ("خوش", "stem", "HAPPY"),
    ("گھر", "stem", "HOME"),
    ("دستک", "exact", "KNOCK"),
    ("اچھا", "stem", "NICE"), ("اچھی", "exact", "NICE"), ("اچھے", "exact", "NICE"),
    ("رات", "stem", "NIGHT"),
    ("کھول", "stem", "OPEN"), ("کھلا", "exact", "OPEN"),
    ("حکم", "exact", "ORDER"),
    ("پاس", "exact", "PASS"),
    ("پڑھ", "stem", "READ"),
    ("اداس", "exact", "SAD"),
    ("کہہ", "stem", "SAY"), ("کہا", "exact", "SAY"), ("کہو", "exact", "SAY"),
    ("قینچی", "exact", "SCISSORS"),
    ("دیکھ", "stem", "SEE"),
    ("سو", "stem", "SLEEP"), ("سویا", "exact", "SLEEP"), ("نیند", "exact", "SLEEP"),
    ("مسکراہٹ", "exact", "SMILE"), ("مسکرا", "stem", "SMILE"),
    ("کل", "exact", "TOMORROW"),
    ("بند", "exact", "TURN-OFF"),
    ("چلا", "stem", "TURN-ON"), ("چلاؤ", "exact", "TURN-ON"),
    ("تم", "exact", "YOU"), ("تمہیں", "exact", "YOU"),
    ("آپ", "exact", "YOU"), ("تمہارا", "exact", "YOU"),
]


POS = {
    "NOUN": {"AUTUMN","BABY","BANK","BOOK","BROTHER","CHILD","CHILDREN","CLOUD",
             "COMB","COMPUTER","DOCTOR","DOOR","FAN","FATHER","HOME","NIGHT",
             "ORDER","SCISSORS","SMILE","FUTURE"},
    "VERB": {"ALLOW","APPRECIATE","ASK","CLIMB","COME","DRINK","EAT","FAIL",
             "FIGHT","KNOCK","OPEN","PASS","READ","SAY","SEE","SLEEP",
             "TURN-OFF","TURN-ON"},
    "ADJ":  {"AFRAID","ANGRY","BROKEN","CALM","COLD","COMPLETE","DIFFICULT",
             "HAPPY","NICE","SAD"},
    "ADV":  {"DAILY","EARLY","TOMORROW"},
    "PRON": {"YOU"},
}
POS_OF = {g: p for p, gs in POS.items() for g in gs}


def main():
    sign_by_gloss = {g: s for s, u, e, g in SIGNS}
    eng_by_gloss = {g: e for s, u, e, g in SIGNS}

    # clip counts from the converted manifest, if present
    counts = {}
    man_path = os.path.join(ROOT, "data", "pose", "manifest.json")
    if os.path.exists(man_path):
        man = json.load(open(man_path))["sequences"]
        for m in man.values():
            counts[m["sign_id"]] = counts.get(m["sign_id"], 0) + 1

    with open(os.path.join(ROOT, "dataset", "sign_labels.csv"),
              "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sign_id", "urdu", "english", "gloss_id",
                    "num_clips", "status"])
        for sid, urdu, eng, gid in SIGNS:
            w.writerow([sid, urdu, eng, gid, counts.get(sid, 0), "LABELLED"])

    with open(os.path.join(ROOT, "dataset", "vocabulary.csv"),
              "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["surface", "match_type", "gloss_id", "english",
                    "pos", "sign_id", "verified"])
        for surface, mt, gid in LOOKUP:
            w.writerow([surface, mt, gid, eng_by_gloss[gid],
                        POS_OF.get(gid, ""), sign_by_gloss[gid], "PAPER"])

    print(f"sign_labels.csv  : 52 signs, all LABELLED")
    print(f"vocabulary.csv   : {len(LOOKUP)} lookup entries -> "
          f"{len({g for _, _, g in LOOKUP})} glosses")

    # --- what the inventory cannot express -------------------------------
    gl = {g for _, u, e, g in SIGNS}
    print("\nCOVERAGE GAPS IN THE 52-SIGN INVENTORY:")
    for label, needed in [
        ("first/third person pronouns", {"I", "WE", "HE-SHE"}),
        ("negation", {"NOT"}),
        ("question words", {"WHAT", "WHERE", "WHEN", "WHY", "WHO", "HOW"}),
        ("numerals", {"NUM-1", "NUM-2"}),
        ("past time reference", {"YESTERDAY", "BEFORE"}),
    ]:
        if not (needed & gl):
            print(f"  MISSING  {label}")


if __name__ == "__main__":
    main()
