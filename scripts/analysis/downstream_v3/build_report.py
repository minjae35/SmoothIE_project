"""Assemble the Korean report: narrative template + generated tables + design log + manifest."""

import re
import subprocess

from common import CHECKPOINTS, OUT, ROOT, sha256, write

HERE = ROOT / "scripts/analysis/downstream_v3"
TEMPLATE = ROOT / "docs/reports/2026-12-05_downstream_src/report_template_KO.md"  # local, untracked
REPORT = ROOT / "docs/reports/2026-12-05_GCv3_VSRv3_downstream_and_leakage_audit_KO.md"
NAMES = {"pooled": "patch-mean", "cls": "CLS", "grid": "2×2 grid", "tfm": "Transformer(2층, 평균 pooling)", "gru": "GRU"}


def tables():
    parts = re.split(r"(?m)^### (표 [A-Z]-\d+)\. ", (OUT / "report_tables.md").read_text())
    return {parts[i]: f"**{parts[i]}. " + parts[i + 1].replace("\n", "**\n", 1).rstrip() for i in range(1, len(parts), 2)}


def design():
    rows = ["| readout | probe | 프레임 간격 | epoch | 창 길이(프레임) | 학습 세트 | 검증 fold |", "|---|---|---:|---:|---:|---:|---:|"]
    pat = re.compile(r"(\w+) (\w+) stride=(\d+) epochs=(\d+) T=(\d+): direction train ([\d.]+) val ([\d.]+)")
    for line in (OUT / "logs/motion_design.log").read_text().splitlines():
        m = pat.match(line)
        if m:
            f, k, s, e, t, tr, va = m.groups()
            rows.append(f"| {NAMES[f]} | {NAMES[k]} | {int(s) / 6:.2f} s | {e} | {t} | {100 * float(tr):.1f} | {100 * float(va):.1f} |")
    return "\n".join(rows)


def manifest():
    files = sorted(HERE.glob("*.py")) + [TEMPLATE]
    results = sorted(p for p in OUT.glob("*.json") if p.name != "manifest.json") + sorted((OUT / "motion").glob("*.npz"))
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    write(OUT / "manifest.json", dict(
        git_head=head,
        checkpoints={a: dict(path=str(p.relative_to(ROOT)), sha256=d) for a, (p, d, _) in CHECKPOINTS.items()},
        code={p.name: sha256(p) for p in files},
        results={str(p.relative_to(OUT)): sha256(p) for p in results}))


def main():
    text = TEMPLATE.read_text()
    for name, body in tables().items():
        assert "{{" + name + "}}" in text, name
        text = text.replace("{{" + name + "}}", body)
    text = text.replace("{{MOTION_DESIGN}}", design())
    text = text.replace("{{SHA_GC}}", CHECKPOINTS["gc_v3"][1]).replace("{{SHA_VSR}}", CHECKPOINTS["vsr_v3"][1])
    assert "{{" not in text, re.findall(r"\{\{.*?\}\}", text)
    REPORT.write_text(text)
    manifest()
    print(REPORT, len(text.splitlines()), "lines")


if __name__ == "__main__":
    main()
