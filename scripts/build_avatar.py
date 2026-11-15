# -*- coding: utf-8 -*-
"""Bundle the avatar viewer into one self-contained offline HTML file.

    python -m scripts.export_motion --demo      # -> outputs/avatar/motion.json
    python -m scripts.build_avatar              # -> outputs/avatar/psl_avatar.html

Inlines avatar/vendor/three.min.js (three.js r128, MIT, see
avatar/vendor/LICENSE-three.txt) and the exported motion into
avatar/viewer.html. The result opens by double-click with no server and no
internet, which is what a defence-room demo needs. Other motion files can still
be loaded into it with its "Load motion…" button.
"""
import argparse
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default=os.path.join(ROOT, "avatar", "viewer.html"))
    ap.add_argument("--three", default=os.path.join(ROOT, "avatar", "vendor", "three.min.js"))
    ap.add_argument("--motion", default=os.path.join(ROOT, "outputs", "avatar", "motion.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "avatar", "psl_avatar.html"))
    args = ap.parse_args()

    html = open(args.template, encoding="utf-8").read()
    three = open(args.three, encoding="utf-8").read()
    motion = open(args.motion, encoding="utf-8").read()
    for name, blob in (("three.js", three), ("motion", motion)):
        # a literal </script> inside an inline script would end it early
        assert "</script" not in blob.lower(), f"{name} contains </script>"
    for marker in ("/*__THREE__*/", "/*__MOTION__*/null"):
        assert html.count(marker) == 1, f"template must contain {marker} once"

    html = html.replace("/*__THREE__*/", three).replace("/*__MOTION__*/null", motion)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
