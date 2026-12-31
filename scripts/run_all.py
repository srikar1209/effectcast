"""
Rebuild the whole project from the raw ASOS file with one command.

    python scripts/run_all.py              # reuse cached model fits if present (minutes)
    python scripts/run_all.py --fresh      # delete all outputs and redo everything (about 1 hour 45 minutes on 2 cores)

Order (the numbers match "Stage N" in the scripts):
  1. Explore       clean data, SRM, drift check
  2. Baselines     simple methods and the scoring harness
  3. Shoppers      shopper-rule check, learning from other tests, fake tests
  4. Calibrate     calibrate the ABM on fake tests (then verify the frozen settings)
  5. Forecast      the real ASOS backtest
  6. Analyze       error analysis, what-if demo, SRM sensitivity
  7. Planner       pre-launch planner: synthetic population checked on real tests
  8. Picker        pick the winning headline before launch (Upworthy; skipped if the data is missing)
  9. Embeddings    same, plus embeddings (downloads a small model from Hugging Face)
 10. Bandit        smart traffic that starts from the headline picker
 Then: tool settings, decision memo, SRM sensitivity rerun, and every automated test.

Logs go to outputs/logs/.
"""

import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "asos.parquet"
OUT = ROOT / "outputs"
LOGS = OUT / "logs"
PREREGS = sorted((ROOT / "preregistration").glob("PREREGISTRATION*.json"))
UPWORTHY = ROOT / "data" / "upworthy"
# settings files that a script re-creates: the frozen copy must match the registered hash, and the
# re-created file must match the frozen copy by VALUE (solvers can differ in the 11th decimal)
FROZEN_COPIES = {"outputs/headline_picker_settings.json": "results/headline_picker_settings.json"}
# registered directly as a results/ file; the re-created outputs/ copy must match it by value
VALUE_CHECKS = {"outputs/embedding_picker_settings.json": "results/embedding_picker_settings.json",
                "outputs/bandit_settings.json": "results/bandit_settings.json"}


def same_values(a, b, tol=1e-8):
    if a.keys() != b.keys():
        return False
    return all(abs(a[k] - b[k]) <= tol * max(1.0, abs(b[k])) if isinstance(b[k], float) else a[k] == b[k]
               for k in b)

STEPS = [
    ("explore: clean + drift check", ["scripts/explore_asos_data.py", str(DATA)], ROOT),
    ("explore: data quality report", ["scripts/data_quality.py", str(DATA)], ROOT),
    ("baselines: simple methods", ["scripts/run_baselines.py"], ROOT),
    ("shoppers: rules check", ["scripts/check_shopper_rules.py"], ROOT),
    ("shoppers: rule check chart", ["scripts/plot_shopper_rules.py"], ROOT),
    ("shoppers: learn from other tests", ["scripts/learn_from_past_tests.py"], ROOT),
    ("shoppers: fake tests", ["scripts/make_fake_tests.py"], ROOT),
    ("calibrate: fit on fake tests", ["scripts/calibrate_abm.py"], ROOT),
    ("calibrate: summary + conformal layer", ["scripts/summarize_calibration.py"], ROOT),
    ("forecast: real ASOS backtest", ["scripts/backtest_abm_on_asos.py"], ROOT),
    ("analyze: error analysis + chart", ["scripts/analyze_forecast_errors.py"], ROOT),
    ("analyze: what-if demo", ["scripts/what_if_demo.py"], ROOT),
    ("planner: check on real tests", ["scripts/validate_test_planner.py"], ROOT),
    ("planner: new test lengths (exploratory)", ["scripts/check_planner_new_lengths.py"], ROOT),
    ("picker: choose settings", ["scripts/develop_headline_picker.py"], ROOT),
    ("picker: locked test", ["scripts/evaluate_headline_picker.py"], ROOT),
    ("picker: learning curve (exploratory)", ["scripts/check_headline_learning_curve.py"], ROOT),
    ("embeddings: turn headlines into numbers (~25 min)", ["scripts/embed_headlines.py"], ROOT),
    ("embeddings: choose settings", ["scripts/develop_embedding_picker.py"], ROOT),
    ("embeddings: locked test", ["scripts/evaluate_embedding_picker.py"], ROOT),
    ("embeddings: save the embedding model", ["scripts/save_embedding_picker.py"], ROOT),
    ("embeddings: chart", ["scripts/plot_headline_picker.py"], ROOT),
    ("bandit: develop", ["scripts/develop_bandit.py"], ROOT),
    ("bandit: locked test (~25 min)", ["scripts/evaluate_bandit.py"], ROOT),
    ("bandit: unseen stories (exploratory)", ["scripts/check_bandit_unseen_stories.py"], ROOT),
    ("bandit: chart", ["scripts/plot_bandit.py"], ROOT),
    ("tool: save priors learned from ASOS", ["scripts/build_priors.py"], ROOT),
    ("tool: calibrate + independent check", ["scripts/calibrate_tool.py"], ROOT),
    ("tool: can the lasting effect be trusted? (exploratory)", ["scripts/check_lasting_effect.py"], ROOT),
    ("tool: decision memo", ["scripts/decision_memo.py"], ROOT),
    ("analyze: SRM sensitivity, build data", ["scripts/check_srm_sensitivity.py"], ROOT),
    ("analyze: SRM sensitivity, baselines", ["../scripts/run_baselines.py"], ROOT / "lenient"),
    ("analyze: SRM sensitivity, ABM", ["../scripts/backtest_abm_on_asos.py"], ROOT / "lenient"),
]


def check_frozen_settings(final=False):
    """
    Frozen files must be byte-for-byte the ones registered before the real tests.
    Registered files under outputs/ (settings chosen by a script) are checked after they are rebuilt.
    """
    reg = {}
    for path in PREREGS:
        reg.update(json.loads(path.read_text())["code_hashes"])
    bad = []
    for f, h in reg.items():
        if f in FROZEN_COPIES:
            copy = ROOT / FROZEN_COPIES[f]
            if hashlib.sha256(copy.read_bytes()).hexdigest()[:12] != h:
                bad.append(f"{FROZEN_COPIES[f]}: does not match the registered hash {h}")
            elif (ROOT / f).exists() and not same_values(json.loads((ROOT / f).read_text()),
                                                         json.loads(copy.read_text())):
                bad.append(f"{f}: re-created settings differ from the frozen copy {FROZEN_COPIES[f]}")
            elif final and UPWORTHY.exists() and not (ROOT / f).exists():
                bad.append(f"{f}: missing")
            continue
        if f.startswith("outputs/") and not (ROOT / f).exists():
            if final and UPWORTHY.exists():
                bad.append(f"{f}: missing")
            continue
        now = hashlib.sha256((ROOT / f).read_bytes()).hexdigest()[:12]
        if now != h:
            bad.append(f"{f}: registered {h}, now {now}")
    for f, copy in VALUE_CHECKS.items():
        if (ROOT / f).exists() and not same_values(json.loads((ROOT / f).read_text()),
                                                   json.loads((ROOT / copy).read_text())):
            bad.append(f"{f}: re-created settings differ from the frozen copy {copy}")
    if bad:
        sys.exit("Frozen model files changed after pre-registration:\n  " + "\n  ".join(bad))
    print("Frozen files match all five pre-registrations")


def main():
    if not DATA.exists():
        sys.exit(f"Put the ASOS file at {DATA} (download: https://osf.io/64jsb/ , "
                 "file asos_digital_experiments_dataset.parquet)")
    check_frozen_settings()
    if "--fresh" in sys.argv:
        for d in [OUT, ROOT / "lenient"]:
            shutil.rmtree(d, ignore_errors=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    (ROOT / "lenient").mkdir(exist_ok=True)
    start = time.time()
    for i, (name, cmd, cwd) in enumerate(STEPS, 1):
        if name.startswith(("picker", "embeddings", "bandit")) and not UPWORTHY.exists():
            print(f"[{i:2d}/{len(STEPS)}] {name:38s} skipped (no Upworthy files in data/upworthy/)")
            continue
        t0 = time.time()
        log = LOGS / f"{i:02d}_{Path(cmd[0]).stem}.log"
        with open(log, "w") as fh:
            r = subprocess.run([sys.executable, "-I", *cmd], cwd=cwd, stdout=fh, stderr=subprocess.STDOUT)
        print(f"[{i:2d}/{len(STEPS)}] {name:38s} {'ok' if r.returncode == 0 else 'FAILED'} "
              f"({time.time() - t0:5.0f}s)  log: {log.relative_to(ROOT)}")
        if r.returncode != 0:
            sys.exit(f"Step failed. See {log}")
    check_frozen_settings(final=True)      # settings chosen by scripts must match what was registered
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT)
    print(f"\nDone in {(time.time() - start) / 60:.1f} minutes. Tests {'passed' if r.returncode == 0 else 'FAILED'}.")
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
