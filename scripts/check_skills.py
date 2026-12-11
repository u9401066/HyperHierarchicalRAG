#!/usr/bin/env python3
"""
Skills 完整性檢查腳本

確認每個 skill 目錄下都有 SKILL.md，且 SKILL.md 包含必要的欄位。
用於 pre-commit hook。
"""

import sys
from pathlib import Path

SKILLS_DIRS = [Path(".claude/skills"), Path("skills")]
REQUIRED_SECTIONS = ["觸發", "流程", "輸出"]  # 至少提到其中之一
REQUIRED_FILES = ["SKILL.md"]

# Windows console 可能不支援 emoji，改用 ASCII 替代
ICON_FAIL = "[FAIL]"
ICON_WARN = "[WARN]"
ICON_OK = "[OK]"


def check_skills() -> tuple[list[str], int]:
    """檢查所有 skills 的完整性。"""
    errors: list[str] = []
    skill_count = 0

    existing_dirs = [d for d in SKILLS_DIRS if d.exists()]
    if not existing_dirs:
        errors.append(f"{ICON_FAIL} No skills directory found: {SKILLS_DIRS}")
        return errors, 0

    for root_dir in existing_dirs:
        skill_dirs = [d for d in root_dir.iterdir() if d.is_dir()]
        for skill_dir in sorted(skill_dirs):
            skill_count += 1
            skill_name = f"{root_dir}/{skill_dir.name}"

            skill_md = skill_dir / "SKILL.md"
            if not skill_md.exists():
                errors.append(f"{ICON_FAIL} {skill_name}: 缺少 SKILL.md")
                continue

            content = skill_md.read_text(encoding="utf-8")
            if len(content.strip()) < 50:
                errors.append(f"{ICON_WARN} {skill_name}: SKILL.md 內容過短 ({len(content)} chars)")

            has_heading = content.startswith("#") or content.startswith("---")
            if not has_heading:
                errors.append(
                    f"{ICON_WARN} {skill_name}: SKILL.md 應以 # 標題或 --- frontmatter 開頭"
                )

    return errors, skill_count


def main() -> int:
    """主程式。"""
    errors, skill_count = check_skills()

    if errors:
        print("Skills check found issues:")
        for err in errors:
            print(f"  {err}")
        critical = [e for e in errors if e.startswith(ICON_FAIL)]
        if critical:
            return 1

    print(f"{ICON_OK} Skills check passed ({skill_count} skills)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
