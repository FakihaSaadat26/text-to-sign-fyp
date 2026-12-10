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


# --- extended vocabulary (S53-S112) ------------------------------------------
# Sign ids, Urdu, English and gloss ids for S53-S112 are kept in
# dataset/sign_labels.csv (rows after S52), recorded by the same five signers
# as the paper's 52. The surface forms below are authored for this project and
# are unverified by a signer: they are marked verified=AUTHOR so they can be
# told apart from the paper's 52.
#
# Collisions resolved here, each a deliberate choice worth defending:
#   پاس   stays PASS (exam). NEAR is نزدیک / قریب only; کے پاس is a
#         compound postposition and is dropped before lookup.
#   بس    BUS, although it also means "enough / just".
#   یہ    HE-SHE: "this" is signed by pointing, as is "he/she". Verify.
#   دے    GIVE only when no compound host precedes it (morphology.py,
#         LIGHT_VERB_HOSTS): دستک دو is KNOCK, کتاب دو is BOOK GIVE.
#   میں   I only where morphology says it is not the postposition "in".
#   آج، اب، ابھی، صبح، شام  are time words handled by morphology.TIME_WORDS;
#         they are listed here too so the lexicon knows their sign ids.
LOOKUP_NEW = [
    ("میں", "exact", "I"), ("مجھے", "exact", "I"), ("مجھ", "exact", "I"),
    ("میرا", "exact", "I"), ("میری", "exact", "I"), ("میرے", "exact", "I"),
    ("ہم", "exact", "WE"), ("ہمیں", "exact", "WE"), ("ہمارا", "exact", "WE"),
    ("ہماری", "exact", "WE"), ("ہمارے", "exact", "WE"),
    ("وہ", "exact", "HE-SHE"), ("اس", "exact", "HE-SHE"), ("ان", "exact", "HE-SHE"),
    ("اسے", "exact", "HE-SHE"), ("انہیں", "exact", "HE-SHE"),
    ("انہوں", "exact", "HE-SHE"), ("یہ", "exact", "HE-SHE"),
    ("ماں", "exact", "MOTHER"), ("امی", "exact", "MOTHER"), ("والدہ", "exact", "MOTHER"),
    ("بہن", "stem", "SISTER"),
    ("دوست", "stem", "FRIEND"),
    ("استاد", "stem", "TEACHER"), ("استانی", "exact", "TEACHER"), ("ٹیچر", "exact", "TEACHER"),
    ("طالبعلم", "stem", "STUDENT"), ("شاگرد", "stem", "STUDENT"),
    ("کیا", "exact", "WHAT"), ("کب", "exact", "WHEN"), ("کون", "exact", "WHO"),
    ("کیسے", "exact", "HOW"),
    ("چل", "stem", "WALK"),
    ("جاگ", "stem", "WAKE-UP"),
    ("کوشش", "exact", "TRY"),
    ("نہیں", "exact", "NO"),
    ("شروع", "exact", "START"),
    ("استعمال", "exact", "USE"),
    ("ڈھونڈ", "stem", "FIND"),
    ("آرام", "exact", "REST"),
    ("شام", "exact", "EVENING"),
    ("جا", "stem", "GO"), ("گیا", "exact", "GO"), ("گئی", "exact", "GO"),
    ("گئے", "exact", "GO"),
    ("وہاں", "exact", "THERE"),
    ("ضرورت", "exact", "NEED"), ("چاہیے", "exact", "NEED"),
    ("دے", "stem", "GIVE"),
    ("دور", "exact", "FAR"),
    ("نزدیک", "exact", "NEAR"), ("قریب", "exact", "NEAR"),
    ("کام", "stem", "WORK"),
    ("کھیل", "stem", "PLAY"),
    ("مدد", "exact", "HELP"),
    ("ساتھ", "exact", "WITH"),
    ("بہت", "exact", "VERY"),
    ("بیٹا", "stem", "SON"), ("بیٹے", "exact", "SON"),
    ("بیٹی", "stem", "DAUGHTER"),
    ("لوگ", "stem", "PEOPLE"),
    ("انتظار", "exact", "WAIT"),
    ("چاول", "exact", "RICE"),
    ("آج", "exact", "TODAY"),
    ("پھل", "stem", "FRUIT"),
    ("ابھی", "exact", "NOW"), ("اب", "exact", "NOW"),
    ("صبح", "exact", "MORNING"),
    ("وقت", "exact", "TIME"),
    ("اسکول", "stem", "SCHOOL"), ("سکول", "stem", "SCHOOL"),
    ("ہسپتال", "stem", "HOSPITAL"), ("اسپتال", "stem", "HOSPITAL"),
    ("بازار", "stem", "MARKET"),
    ("مسجد", "stem", "MOSQUE"),
    ("دفتر", "stem", "OFFICE"),
    ("جوس", "exact", "JUICE"),
    ("روٹی", "stem", "BREAD"),
    ("چائے", "exact", "TEA"),
    ("دودھ", "exact", "MILK"),
    ("دوائی", "stem", "MEDICINE"), ("دوا", "stem", "MEDICINE"),
    ("بس", "stem", "BUS"),
    ("آسان", "exact", "EASY"),
    ("گاڑی", "stem", "CAR"),
    ("نام", "exact", "NAME"),
    ("بیمار", "exact", "SICK"),
    ("مصروف", "exact", "BUSY"),
    ("بارش", "exact", "RAIN"),
    ("گرم", "exact", "HOT"),
]

POS_NEW = {
    "NOUN": {"MOTHER", "SISTER", "FRIEND", "TEACHER", "STUDENT", "SON",
             "DAUGHTER", "PEOPLE", "RICE", "FRUIT", "TIME", "SCHOOL",
             "HOSPITAL", "MARKET", "MOSQUE", "OFFICE", "JUICE", "BREAD", "TEA",
             "MILK", "MEDICINE", "BUS", "CAR", "NAME", "RAIN"},
    "VERB": {"WALK", "WAKE-UP", "TRY", "START", "USE", "FIND", "REST", "GO",
             "NEED", "GIVE", "WORK", "PLAY", "HELP", "WAIT"},
    "ADJ":  {"FAR", "NEAR", "EASY", "SICK", "BUSY", "HOT"},
    "ADV":  {"EVENING", "THERE", "VERY", "TODAY", "NOW", "MORNING", "WITH"},
    "PRON": {"I", "WE", "HE-SHE", "WHAT", "WHEN", "WHO", "HOW"},
    "PART": {"NO"},
}


def load_new_signs():
    """(sign_id, urdu, english, gloss_id) rows for S53+ from sign_labels.csv."""
    path = os.path.join(ROOT, "dataset", "sign_labels.csv")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig") as f:
        return [(r["sign_id"], r["urdu"], r["english"], r["gloss_id"])
                for r in csv.DictReader(f) if int(r["sign_id"][1:]) > 52]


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
POS_OF.update({g: p for p, gs in POS_NEW.items() for g in gs})


def main():
    sign_by_gloss = {g: s for s, u, e, g in SIGNS}
    eng_by_gloss = {g: e for s, u, e, g in SIGNS}
    new = load_new_signs()        # read before sign_labels.csv is rewritten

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
        for sid, urdu, eng, gid in list(SIGNS) + new:
            w.writerow([sid, urdu, eng, gid, counts.get(sid, 0), "LABELLED"])

    with open(os.path.join(ROOT, "dataset", "vocabulary.csv"),
              "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["surface", "match_type", "gloss_id", "english",
                    "pos", "sign_id", "verified"])
        for surface, mt, gid in LOOKUP:
            w.writerow([surface, mt, gid, eng_by_gloss[gid],
                        POS_OF.get(gid, ""), sign_by_gloss[gid], "PAPER"])
        new_sign = {g: s for s, u, e, g in new}
        new_eng = {g: e for s, u, e, g in new}
        if new:
            missing = set(new_sign) - {g for _, _, g in LOOKUP_NEW}
            assert not missing, f"new signs with no surface form: {missing}"
            for surface, mt, gid in LOOKUP_NEW:
                w.writerow([surface, mt, gid, new_eng[gid], POS_OF[gid],
                            new_sign[gid], "AUTHOR"])

    print(f"sign_labels.csv  : {52 + len(new)} signs, all LABELLED")
    print(f"vocabulary.csv   : {len(LOOKUP)} lookup entries -> "
          f"{len({g for _, _, g in LOOKUP})} glosses (paper)")
    if new:
        print(f"                 + {len(LOOKUP_NEW)} entries -> "
              f"{len({g for _, _, g in LOOKUP_NEW})} glosses (extended, AUTHOR)")

    # --- what the inventory cannot express -------------------------------
    gl = {g for _, u, e, g in SIGNS} | set(new_sign)
    print("\nCOVERAGE GAPS IN THE 52-SIGN INVENTORY:")
    for label, needed in [
        ("first/third person pronouns", {"I", "WE", "HE-SHE"}),
        ("negation", {"NOT", "NO"}),
        ("question words", {"WHAT", "WHERE", "WHEN", "WHY", "WHO", "HOW"}),
        ("numerals", {"NUM-1", "NUM-2"}),
        ("past time reference", {"YESTERDAY", "BEFORE"}),
    ]:
        if not (needed & gl):
            print(f"  MISSING  {label}")


if __name__ == "__main__":
    main()
