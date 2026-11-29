from __future__ import annotations

import shutil
import zipfile
from pathlib import Path


ROOT = Path(r"E:\blue_bird\download_data\理论测试集\annotation\event_cards_expansion_draft\09_round_C2_IFT2_boundary_retest_package")
EVAL = ROOT / "round_C2_evaluation"
PKG = EVAL / "round_C2_adjudication_package"


def main() -> None:
    if PKG.exists():
        shutil.rmtree(PKG)
    (PKG / "shared").mkdir(parents=True, exist_ok=True)
    shutil.copy2(EVAL / "round_C2_disagreement_queue.csv", PKG / "round_C2_disagreement_queue.csv")
    shutil.copy2(ROOT / "shared" / "AE33_04A_B_boundary_note.md", PKG / "shared" / "AE33_04A_B_boundary_note.md")
    shutil.copy2(ROOT / "shared" / "formal_round_C2_protocol_v1.0.md", PKG / "shared" / "formal_round_C2_protocol_v1.0.md")
    (PKG / "round_C2_adjudication_protocol.md").write_text(
        """# Round C2 Adjudication Protocol

Only adjudicate the 3 disagreement rows in `round_C2_disagreement_queue.csv`.

Fill only:

```text
adjudicated_label
adjudication_reason
systematic_boundary_error_final
```

Allowed labels:

```text
supports_candidate_A
supports_candidate_B
supports_both
supports_shared_parent_only
supports_neither
insufficient_context
```

Use the v3.1 AE33_04A/B boundary note. Do not use hidden key, expected heuristic labels, external search, images, parent threads, AI tools, or reviewer identities.

Set `systematic_boundary_error_final=true` only if the AE33_04A/B boundary remains structurally unstable after the v3.1 clarification. Otherwise use `false`.
""",
        encoding="utf-8",
    )

    zip_path = EVAL / "round_C2_adjudication_package.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in PKG.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(PKG.parent))
    print(zip_path)


if __name__ == "__main__":
    main()
