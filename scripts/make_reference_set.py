# -*- coding: utf-8 -*-
"""Generate dataset/reference_sentences.csv.

IMPORTANT, AND SAY THIS IN YOUR REPORT: these gold glosses were authored from
published descriptions of sign-language grammar, restricted to the 52-sign WLPSL inventory (verb-final order, time
fronting, sentence-final wh-signs, post-verbal negation). They have NOT been
validated by a fluent PSL signer or a certified interpreter. Until they are,
every number computed against this file is a development metric, not a research
result. Getting an interpreter to review and correct this file is the single
highest-value task in Week 2.

The set is deliberately small (60). The plan calls for 300. Expand it with the
interpreter, keeping the same construction balance shown in the `construction`
column so the held-out split stays representative.
"""
import csv
import os

ROWS = [
    # id, urdu, english, gold gloss, construction
    ("s001", "تم کتاب پڑھتے ہو", "You read a book", "YOU BOOK READ", "declarative"),
    ("s002", "کل ڈاکٹر آئے گا", "The doctor will come tomorrow", "TOMORROW DOCTOR COME", "future"),
    ("s003", "دروازہ کھولو", "Open the door", "DOOR OPEN", "imperative"),
    ("s004", "بچہ سوتا ہے", "The child sleeps", "CHILD SLEEP", "declarative"),
    ("s005", "پنکھا چلاؤ", "Turn on the fan", "FAN TURN-ON", "imperative"),
    ("s006", "پنکھا بند کرو", "Turn off the fan", "FAN TURN-OFF", "imperative"),
    ("s007", "بھائی خوش ہے", "Brother is happy", "BROTHER HAPPY", "copula"),
    ("s008", "رات سرد ہے", "The night is cold", "NIGHT COLD", "copula"),
    ("s009", "والد گھر آئے", "Father came home", "HOME FATHER COME", "declarative"),
    ("s010", "کمپیوٹر ٹوٹا ہوا ہے", "The computer is broken", "COMPUTER BROKEN", "copula"),
    ("s011", "بچے کھاتے ہیں", "The children eat", "CHILDREN EAT", "declarative"),
    ("s012", "تم پیو", "You drink", "YOU DRINK", "imperative"),
    ("s013", "ڈاکٹر دیکھتا ہے", "The doctor sees", "DOCTOR SEE", "declarative"),
    ("s014", "بھائی اداس ہے", "Brother is sad", "BROTHER SAD", "copula"),
    ("s015", "تم جلدی آؤ", "Come early", "EARLY YOU COME", "imperative"),
    ("s016", "بچہ روزانہ پڑھتا ہے", "The child reads daily", "DAILY CHILD READ", "declarative"),
    ("s017", "دستک دو", "Knock", "KNOCK", "imperative"),
    ("s018", "کتاب مشکل ہے", "The book is difficult", "BOOK DIFFICULT", "copula"),
    ("s019", "والد غصہ ہیں", "Father is angry", "FATHER ANGRY", "copula"),
    ("s020", "تم مسکراؤ", "You smile", "YOU SMILE", "imperative"),
    ("s021", "بادل ہیں", "There are clouds", "CLOUD", "fragment"),
    ("s022", "بچے لڑتے ہیں", "The children fight", "CHILDREN FIGHT", "declarative"),
    ("s023", "تم پوچھو", "You ask", "YOU ASK", "imperative"),
    ("s024", "کمپیوٹر چلاؤ", "Turn on the computer", "COMPUTER TURN-ON", "imperative"),
    ("s025", "بینک کھلا ہے", "The bank is open", "BANK OPEN", "copula"),
    ("s026", "تم کہو", "You say", "YOU SAY", "imperative"),
    ("s027", "بچہ خوفزدہ ہے", "The child is afraid", "CHILD AFRAID", "copula"),
    ("s028", "قینچی دیکھو", "Look at the scissors", "SCISSORS SEE", "imperative"),
    ("s029", "تم چڑھو", "You climb", "YOU CLIMB", "imperative"),
    ("s030", "تم ناکام ہو گے", "You will fail", "FUTURE YOU FAIL", "future"),
    ("s031", "تم پاس کرو گے", "You will pass", "FUTURE YOU PASS", "future"),
    ("s032", "والد اجازت دیں گے", "Father will allow", "FUTURE FATHER ALLOW", "future"),
    ("s033", "تم اچھے ہو", "You are nice", "YOU NICE", "copula"),
    ("s034", "خزاں آئی", "Autumn came", "AUTUMN COME", "declarative"),
    ("s035", "بچہ پر سکون ہے", "The child is calm", "CHILD CALM", "copula"),
    ("s036", "ڈاکٹر حکم دیتا ہے", "The doctor orders", "DOCTOR ORDER", "declarative"),
    ("s037", "تم تعریف کرو", "You appreciate", "YOU APPRECIATE", "imperative"),
    ("s038", "گھر جلدی آؤ", "Come home early", "EARLY HOME COME", "imperative"),
    ("s039", "بھائی سوتا ہے", "Brother sleeps", "BROTHER SLEEP", "declarative"),
    ("s040", "تم کتاب دیکھو", "Look at the book", "YOU BOOK SEE", "imperative"),
    ("s041", "بچے خوش ہیں", "The children are happy", "CHILDREN HAPPY", "copula"),
    ("s042", "رات مشکل ہے", "The night is difficult", "NIGHT DIFFICULT", "copula"),
    ("s043", "پنکھا ٹوٹا ہوا ہے", "The fan is broken", "FAN BROKEN", "copula"),
    ("s044", "دروازہ بند کرو", "Close the door", "DOOR TURN-OFF", "imperative"),
    ("s045", "تم پڑھو", "You read", "YOU READ", "imperative"),
    ("s046", "بچہ دستک دیتا ہے", "The child knocks", "CHILD KNOCK", "declarative"),
    ("s047", "تم روزانہ آتے ہو", "You come daily", "DAILY YOU COME", "declarative"),
    ("s048", "والد بینک آئے", "Father came to the bank", "BANK FATHER COME", "declarative"),
    ("s049", "تم مسکراتے ہو", "You smile", "YOU SMILE", "declarative"),
    ("s050", "کتاب کھولو", "Open the book", "BOOK OPEN", "imperative"),
    ("s051", "تم دیکھتے ہو", "You see", "YOU SEE", "declarative"),
    ("s052", "بھائی کمپیوٹر پڑھتا ہے", "Brother studies computers", "BROTHER COMPUTER READ", "declarative"),
    ("s053", "تم خوش ہو", "You are happy", "YOU HAPPY", "copula"),
    ("s054", "بچے مسکراتے ہیں", "The children smile", "CHILDREN SMILE", "declarative"),
    ("s055", "ڈاکٹر اچھا ہے", "The doctor is nice", "DOCTOR NICE", "copula"),
    ("s056", "تم کل آؤ گے", "You will come tomorrow", "TOMORROW YOU COME", "future"),
    ("s057", "مکمل ہے", "It is complete", "COMPLETE", "fragment"),
    ("s058", "کنگھی دیکھو", "Look at the comb", "COMB SEE", "imperative"),
    ("s059", "بچہ کتاب پڑھتا ہے", "The child reads a book", "CHILD BOOK READ", "declarative"),
    ("s060", "تم مستقبل میں ڈاکٹر ہو گے", "You will be a doctor in future", "FUTURE YOU DOCTOR", "future"),
]

HELDOUT_EVERY = 3  # every third sentence is held out -> 20 of 60


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, "dataset", "reference_sentences.csv")
    heldout_path = os.path.join(root, "dataset", "heldout_ids.txt")

    heldout = []
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "urdu", "english", "gloss", "construction",
                    "annotator", "verified", "split"])
        for i, (sid, urdu, eng, gloss, cons) in enumerate(ROWS):
            split = "heldout" if i % HELDOUT_EVERY == 2 else "train"
            if split == "heldout":
                heldout.append(sid)
            w.writerow([sid, urdu, eng, gloss, cons,
                        "author-unverified", "NO", split])

    with open(heldout_path, "w", encoding="utf-8") as f:
        f.write("\n".join(heldout) + "\n")

    print(f"wrote {len(ROWS)} sentences -> {out}")
    print(f"heldout: {len(heldout)} -> {heldout_path}")


if __name__ == "__main__":
    main()
