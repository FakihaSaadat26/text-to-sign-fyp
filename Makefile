.PHONY: eval pose demo test
eval:
	python3 -m eval.run_gloss_eval --split heldout
pose:
	python3 -m pose.convert_psl_pose --src $(SRC) --out data/pose
	python3 -m pose.quality_report --pose data/pose --out outputs
demo:
	python3 scripts/demo.py
test:
	pytest -q tests
