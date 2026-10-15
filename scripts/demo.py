# -*- coding: utf-8 -*-
"""Interactive-style demo: translate a few Urdu sentences and show the detail."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from text2gloss.translate import Translator

SAMPLES = ["میں ہسپتال جاتا ہوں", "ڈاکٹر کہاں ہے؟", "کل میں ڈاکٹر سے ملوں گا",
           "میں نے دوا نہیں لی", "کیا آپ کو بخار ہے؟", "کمرہ نمبر 12 میں جائیں"]

def main():
    t = Translator()
    args = sys.argv[1:] or SAMPLES
    for s in args:
        toks, ctx = t.translate(s)
        print("\nURDU :", s)
        print("GLOSS:", " ".join(x.gloss_id for x in toks))
        print(f"       tense={ctx.tense} wh={ctx.is_wh_question} "
              f"yn={ctx.is_yn_question} neg={ctx.is_negated}")
        for x in toks:
            extra = []
            if x.nmm: extra.append("nmm=" + ",".join(x.nmm))
            if x.is_fingerspelled: extra.append("fingerspelled")
            if x.duration_hint != 1.0: extra.append(f"dur={x.duration_hint}")
            print(f"         {x.gloss_id:<14}{' '.join(extra)}")
        print("       rules:", ", ".join(sorted(set(ctx.fired))))

if __name__ == "__main__":
    main()
