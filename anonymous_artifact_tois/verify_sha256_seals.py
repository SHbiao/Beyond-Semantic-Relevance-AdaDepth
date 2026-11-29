"""Self-contained SHA-256 Pre-Gold Freeze Verifier for ACM TOIS Reviewers."""
import hashlib, json, pathlib

ART = pathlib.Path(__file__).resolve().parent
man = json.loads((ART / "manifests" / "RESERVE_160_MASTER_PRE_GOLD_FREEZE.json").read_text(encoding="utf-8"))
search = [
    ART / "frozen_predictions" / "adadepth_v1_frozen",
    ART / "frozen_predictions" / "modern_ir_nli_baselines",
    ART / "frozen_predictions" / "hn_pre_gold_llm_scores",
]
ok = 0
for fn, meta in man["files"].items():
    found = next((d / fn for d in search if (d / fn).exists()), None)
    assert found is not None, f"Missing {fn}"
    got = hashlib.sha256(found.read_bytes()).hexdigest()
    assert got == meta["sha256"], f"Hash mismatch for {fn}"
    ok += 1
print(f"[VERIFIED] {ok}/{len(man['files'])} Stage-2 Reserve-160 pre-Gold SHA-256 hashes match identically!")
