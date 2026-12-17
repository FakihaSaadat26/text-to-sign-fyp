.PHONY: eval pose demo test
eval:
	python3 -m eval.run_gloss_eval --split heldout
pose:
	# SRC = raw S53-S112 (16:9); S1-S52 are taken from data/pose
	python3 -m pose.convert_psl_pose --src $(SRC) --aspect 16:9 --merge data/pose --out data/pose_ar
	python3 -m pose.quality_report --pose data/pose_ar --out outputs
demo:
	python3 scripts/demo.py
test:
	pytest -q tests
