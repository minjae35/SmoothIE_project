"""Markdown tables for the report, generated from the result JSON files (no hand-copied numbers)."""
from common import ARMS, OUT, read

A = ARMS
C = ("gc_v3-frozen", "vsr_v3-frozen", "vsr_v3-gc_v3")


def pc(x, sign=False):
    return f"{100 * x:+.2f}" if sign else f"{100 * x:.2f}"


def ci(d):
    lo, hi = d["ci95"] if "ci95" in d else (d["lo"], d["hi"])
    return f"{pc(d['mean'], True)} [{pc(lo, True)}, {pc(hi, True)}]"


def retrieval(out):
    r = read(OUT / "retrieval_audit.json")
    P = r["protocols"]
    rows = [
        ("R0 기존 프로토콜 (dev 72, category 내 gallery 24장, 양방향)", "dev72/original(within-category,both directions,full frame)"),
        ("R0 중 학습 category(동물 4종, 24개)", "dev72/original/seen-category(animals)"),
        ("R0 중 미학습 category(8종, 48개)", "dev72/original/unseen-category"),
        ("R0, CLS readout", "dev72/cls/gallery=category"),
        ("dev 72, 전체 category gallery(288장)", "dev72/pooled/gallery=all"),
        ("R1 독립 73, 기존과 같은 규칙(양방향)", "new73/pooled/gallery=category"),
        ("R1 독립 73, 2026-11-28 잠금 규칙(ryplus→rxplus)", "new73/pooled/gallery=category/ryplus->rxplus only (2026-11-28 lock)"),
        ("R1, CLS readout", "new73/cls/gallery=category"),
        ("독립 73, 전체 category gallery(292장)", "new73/pooled/gallery=all"),
        ("R2 통합 gallery 181개(724장), query=독립 73", "joint181-gallery/pooled/queries=new73 (ryplus->rxplus)"),
        ("R2 통합 gallery 181개(724장), query=dev 72", "joint181-gallery/pooled/queries=dev72 (ryplus->rxplus)"),
    ]
    out.append("### 표 R-1. Toybox 검색 mAP (%), 물체 단위 평균\n")
    out.append("| 프로토콜 | Frozen | GC_v3 | VSR_v3 | GC_v3 − Frozen [95% CI] | VSR_v3 − GC_v3 [95% CI] | 향상/하락 물체 수 (GC_v3 vs Frozen) |")
    out.append("|---|---:|---:|---:|---:|---:|---:|")
    for label, k in rows:
        m = P[k]["map"]
        out.append(f"| {label} | {pc(m[A[0]]['mean'])} | {pc(m[A[1]]['mean'])} | {pc(m[A[2]]['mean'])} | {ci(m[C[0]])} | {ci(m[C[2]])} | {m[C[0]]['objects_improved']} / {m[C[0]]['objects_worse']} (n={m['n_objects']}) |")
    out.append("")
    out.append("### 표 R-2. 촬영 context 통제 (mAP %, 물체 단위 평균)\n")
    out.append("| 입력 | gallery | Frozen | GC_v3 | VSR_v3 | GC_v3 − Frozen [95% CI] |")
    out.append("|---|---|---:|---:|---:|---:|")
    for cohort, name in (("dev72", "dev 72"), ("new73", "독립 73")):
        for variant, vn in (("pooled", "전체 프레임"), ("centre_pooled", "중앙 crop만"), ("border_pooled", "가장자리만(중앙 가림)")):
            for scope, sn in (("category", "category 내"), ("all", "전체 category")):
                k = f"{cohort}/{variant}/gallery={scope}"
                if k not in P:
                    k = "dev72/original(within-category,both directions,full frame)"
                m = P[k]["map"]
                out.append(f"| {name}, {vn} | {sn} | {pc(m[A[0]]['mean'])} | {pc(m[A[1]]['mean'])} | {pc(m[A[2]]['mean'])} | {ci(m[C[0]])} |")
    for variant, vn in (("pooled", "전체 프레임"), ("centre_pooled", "중앙 crop만"), ("border_pooled", "가장자리만(중앙 가림)")):
        m = P[f"joint181-gallery/{variant}/queries=new73 (ryplus->rxplus)"]["map"]
        out.append(f"| 독립 73, {vn} | 통합 181개 | {pc(m[A[0]]['mean'])} | {pc(m[A[1]]['mean'])} | {pc(m[A[2]]['mean'])} | {ci(m[C[0]])} |")
    out.append("")
    out.append("### 표 R-3. Encoder를 쓰지 않는 context 기술자만으로 얻는 mAP (%)\n")
    out.append("| cohort | 기술자 | category 내 gallery | 전체 category gallery |")
    out.append("|---|---|---:|---:|")
    for cohort, name in (("dev72", "dev 72"), ("new73", "독립 73")):
        d = P[f"{cohort}/context-only descriptors (no encoder)"]
        for k, kn in (("border_colour_hist", "가장자리 RGB 히스토그램(512 bin)"), ("border_colour_stats", "가장자리 RGB 평균·표준편차(6차원)")):
            out.append(f"| {name} | {kn} | {pc(d[k]['category'])} | {pc(d[k]['all'])} |")
    ch = r["chance_map"]
    out.append(f"\n무작위 순위의 기대 mAP: gallery 24장·정답 4장 {pc(ch['gallery24_pos4'])}%, 288장 {pc(ch['gallery288_pos4'])}%, 724장 {pc(ch['gallery724_pos4'])}%.\n")
    out.append("### 표 R-4. Recall@1 (%)\n")
    out.append("| 프로토콜 | Frozen | GC_v3 | VSR_v3 |")
    out.append("|---|---:|---:|---:|")
    for label, k in rows:
        if "recall_at_1" in P[k]:
            m = P[k]["recall_at_1"]
            out.append(f"| {label} | {pc(m[A[0]]['mean'])} | {pc(m[A[1]]['mean'])} | {pc(m[A[2]]['mean'])} |")
    out.append("")


def abo(out):
    a = read(OUT / "abo_multiview_pooled_set.json")
    c = read(OUT / "abo_multiview_cls.json")
    cells = a["cells"]
    sel = ["K=1,D=5", "K=2,D=5", "K=2,D=90", "K=4,D=5", "K=4,D=30", "K=4,D=90", "K=8,D=5", "K=8,D=45", "K=12,D=5", "K=12,D=30"]

    def lab(cell):
        k, d = cell.split(",")
        return f"{k[2:]} / {d[2:]}°" if k != "K=1" else "1 / –"

    for agg, an in (("macro", "macro accuracy(class 평균)"), ("micro", "top-1 accuracy(물체 평균)")):
        out.append(f"### 표 A-{1 if agg == 'macro' else 2}. ABO, linear probe + view 융합, patch-mean readout, {an} (%)\n")
        out.append("| view 수 K / 간격 Δ | Frozen [95% CI] | GC_v3 | VSR_v3 | GC_v3 − Frozen [95% CI] | VSR_v3 − Frozen [95% CI] | VSR_v3 − GC_v3 [95% CI] |")
        out.append("|---|---:|---:|---:|---:|---:|---:|")
        m = a["readouts"]["linear"][agg]
        for cell in sel:
            j = cells.index(cell)
            g = lambda n: dict(mean=m[n]["mean"][j], lo=m[n]["lo"][j], hi=m[n]["hi"][j])
            f0 = g(A[0])
            out.append(f"| {lab(cell)} | {pc(f0['mean'])} [{pc(f0['lo'])}, {pc(f0['hi'])}] | {pc(g(A[1])['mean'])} | {pc(g(A[2])['mean'])} | {ci(g(C[0]))} | {ci(g(C[1]))} | {ci(g(C[2]))} |")
        out.append("")
    out.append("### 표 A-3. ABO, probe·readout별 GC_v3 − Frozen (macro accuracy, %p)\n")
    out.append("| probe / readout | K=1 | K=4, Δ=5° | K=4, Δ=90° | K=12, Δ=30° | 40개 조건 중 CI가 0을 벗어난 수(음/양) | VSR_v3 − GC_v3 범위 |")
    out.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, src, ro in (("linear / patch-mean", a, "linear"), ("kNN / patch-mean", a, "knn"), ("set-attention / patch-mean", a, "set"),
                          ("linear / CLS", c, "linear"), ("kNN / CLS", c, "knn")):
        m = src["readouts"][ro]["macro"]
        d = m[C[0]]
        row = []
        for cell in a["primary_cells"]:
            j = cells.index(cell)
            row.append(ci(dict(mean=d["mean"][j], lo=d["lo"][j], hi=d["hi"][j])))
        v = m[C[2]]["mean"]
        out.append(f"| {name} | " + " | ".join(row) + f" | {sum(h < 0 for h in d['hi'])} / {sum(l > 0 for l in d['lo'])} | {pc(min(v), True)} ~ {pc(max(v), True)} |")
    out.append("")
    out.append("### 표 A-4. ABO, 절대 수준 (macro accuracy %, Frozen / GC_v3 / VSR_v3)\n")
    out.append("| probe / readout | K=1 | K=4, Δ=5° | K=4, Δ=90° | K=12, Δ=30° |")
    out.append("|---|---:|---:|---:|---:|")
    for name, src, ro in (("linear / patch-mean", a, "linear"), ("kNN / patch-mean", a, "knn"), ("set-attention / patch-mean", a, "set"),
                          ("linear / CLS", c, "linear"), ("kNN / CLS", c, "knn")):
        m = src["readouts"][ro]["macro"]
        row = []
        for cell in a["primary_cells"]:
            j = cells.index(cell)
            row.append(" / ".join(pc(m[x]["mean"][j]) for x in A))
        out.append(f"| {name} | " + " | ".join(row) + " |")
    out.append("")
    out.append("### 표 A-5. ABO, 단일 view 대비 융합 이득 (linear, patch-mean, macro accuracy %p)\n")
    out.append("| 조건 | Frozen | GC_v3 | VSR_v3 | 이득의 차이 GC_v3 − Frozen [95% CI] |")
    out.append("|---|---:|---:|---:|---:|")
    g = a["gain_over_single_view"]["linear"]["macro"]
    for cell in ["K=4,D=5", "K=4,D=90", "K=12,D=5", "K=12,D=30"]:
        j = cells.index(cell)
        out.append(f"| K={lab(cell).replace(' / ', ', Δ=')} | {pc(g[A[0]]['mean'][j], True)} | {pc(g[A[1]]['mean'][j], True)} | {pc(g[A[2]]['mean'][j], True)} | {ci(dict(mean=g[C[0]]['mean'][j], lo=g[C[0]]['lo'][j], hi=g[C[0]]['hi'][j]))} |")
    out.append("")
    out.append("### 표 A-6. ABO 전체 격자: Frozen macro accuracy (%) 와 괄호 안 GC_v3 − Frozen (%p), linear·patch-mean\n")
    ds = [5, 10, 15, 30, 45, 60, 90, 120, 180]
    out.append("| K \\ Δ | " + " | ".join(f"{d}°" for d in ds) + " |")
    out.append("|---|" + "---:|" * len(ds))
    m = a["readouts"]["linear"]["macro"]
    for k in (2, 3, 4, 6, 8, 12):
        row = []
        for d in ds:
            cell = f"K={k},D={d}"
            if cell in cells:
                j = cells.index(cell)
                star = "*" if m[C[0]]["hi"][j] < 0 or m[C[0]]["lo"][j] > 0 else ""
                row.append(f"{pc(m[A[0]]['mean'][j])} ({pc(m[C[0]]['mean'][j], True)}{star})")
            else:
                row.append("–")
        out.append(f"| {k} | " + " | ".join(row) + " |")
    j = cells.index("K=1,D=5")
    out.append(f"\nK=1: {pc(m[A[0]]['mean'][j])} ({pc(m[C[0]]['mean'][j], True)}*). `*`는 95% 구간이 0을 포함하지 않는 조건.\n")
    out.append(f"물체 {a['objects']}개(희귀 class 제외 {a['objects_dropped_rare_class']}개), family {a['families']}개, class {len(a['classes'])}개, 최다 class 비율 {pc(a['chance_micro'])}%. class별 물체 수: " + ", ".join(f"{k} {v}" for k, v in a["classes"].items()) + ".\n")


def motion(out):
    strides = (1, 2, 4, 6)
    sec = {1: "0.17", 2: "0.33", 4: "0.67", 6: "1.00"}
    out.append("### 표 M-1. Toybox 회전 방향 정확도 (%), 시간 대칭 프로토콜, GRU probe, 물체 단위 평균\n")
    out.append("| readout | 프레임 간격(s) | 조건 | Frozen | GC_v3 | VSR_v3 | GC_v3 − Frozen [95% CI] | VSR_v3 − GC_v3 [95% CI] |")
    out.append("|---|---:|---|---:|---:|---:|---:|---:|")
    for feature, fn in (("pooled", "patch-mean"), ("cls", "CLS"), ("grid", "2×2 grid")):
        c = read(OUT / f"motion_{feature}_gru_sym.json")["cells"]
        for s in strides:
            for cond, cn in (("ordered", "순서 유지"), ("shuffled", "순서 섞음")):
                d = c[f"s{s}|{cond}"]["direction"]
                out.append(f"| {fn} | {sec[s]} | {cn} | {pc(d[A[0]]['mean'])} | {pc(d[A[1]]['mean'])} | {pc(d[A[2]]['mean'])} | {ci(d[C[0]])} | {ci(d[C[2]])} |")
        d = c["s6|single"]["direction"]
        out.append(f"| {fn} | – | 단일 프레임 | {pc(d[A[0]]['mean'])} | {pc(d[A[1]]['mean'])} | {pc(d[A[2]]['mean'])} | {ci(d[C[0]])} | {ci(d[C[2]])} |")
        d = c["mean|ordered"]["direction"]
        out.append(f"| {fn} | 4개 간격 평균 | 순서 유지 | {pc(d[A[0]]['mean'])} | {pc(d[A[1]]['mean'])} | {pc(d[A[2]]['mean'])} | {ci(d[C[0]])} | {ci(d[C[2]])} |")
    out.append("")
    out.append("### 표 M-2. 9-way 변환 인식과 축 인식 (%), 시간 대칭 프로토콜, 4개 간격 평균\n")
    out.append("| readout | 지표 | 조건 | Frozen | GC_v3 | VSR_v3 | GC_v3 − Frozen [95% CI] |")
    out.append("|---|---|---|---:|---:|---:|---:|")
    for feature, fn in (("pooled", "patch-mean"), ("cls", "CLS"), ("grid", "2×2 grid")):
        c = read(OUT / f"motion_{feature}_gru_sym.json")["cells"]
        for metric, mn in (("nine_way", "9-way"), ("axis", "축 6-way")):
            for cond, cn in (("mean|ordered", "순서 유지"), ("mean|shuffled", "순서 섞음"), ("s6|single", "단일 프레임")):
                d = c[cond][metric]
                out.append(f"| {fn} | {mn} | {cn} | {pc(d[A[0]]['mean'])} | {pc(d[A[1]]['mean'])} | {pc(d[A[2]]['mean'])} | {ci(d[C[0]])} |")
    out.append("")
    out.append("### 표 M-3. 자연 프로토콜(영상 그대로, 시간 대칭화 없음), 4개 간격 평균 (%)\n")
    out.append("| readout | 지표 | 조건 | Frozen | GC_v3 | VSR_v3 | GC_v3 − Frozen [95% CI] |")
    out.append("|---|---|---|---:|---:|---:|---:|")
    for feature, fn in (("pooled", "patch-mean"), ("grid", "2×2 grid")):
        c = read(OUT / f"motion_{feature}_gru_natural.json")["cells"]
        for metric, mn in (("nine_way", "9-way"), ("axis", "축 6-way"), ("direction", "회전 방향")):
            for cond, cn in (("mean|ordered", "순서 유지"), ("mean|shuffled", "순서 섞음"), ("s6|single", "단일 프레임")):
                d = c[cond][metric]
                out.append(f"| {fn} | {mn} | {cn} | {pc(d[A[0]]['mean'])} | {pc(d[A[1]]['mean'])} | {pc(d[A[2]]['mean'])} | {ci(d[C[0]])} |")
    out.append("")
    out.append("### 표 M-4. 회전축별 방향 정확도 (%), 시간 대칭, 순서 유지\n")
    out.append("| readout | 간격(s) | 축 | Frozen | GC_v3 | VSR_v3 | GC_v3 − Frozen [95% CI] |")
    out.append("|---|---:|---|---:|---:|---:|---:|")
    for feature, fn in (("pooled", "patch-mean"), ("grid", "2×2 grid")):
        c = read(OUT / f"motion_{feature}_gru_sym.json")["cells"]
        for s in (1, 2, 6):
            for ax in ("rx", "ry", "rz"):
                d = c[f"s{s}|ordered/direction_by_axis"][ax]
                out.append(f"| {fn} | {sec[s]} | {ax} | {pc(d[A[0]]['mean'])} | {pc(d[A[1]]['mean'])} | {pc(d[A[2]]['mean'])} | {ci(d[C[0]])} |")
    out.append("")
    out.append("### 표 M-5. Encoder가 본 적 없는 물체 24개의 ryplus 영상 (%), 시간 대칭 probe를 학습 클립 755개 전체로 적합\n")
    out.append("| readout | 간격(s) | 정방향을 ry+로 | 역재생을 ry−로 | 균형 정확도 Frozen / GC_v3 / VSR_v3 | GC_v3 − Frozen [95% CI] |")
    out.append("|---|---:|---:|---:|---:|---:|")
    for feature, fn in (("pooled", "patch-mean"), ("cls", "CLS"), ("grid", "2×2 grid")):
        c = read(OUT / f"motion_{feature}_gru_sym.json")["cells"]
        for s in strides:
            h = c[f"s{s}|held24"]
            f = " / ".join(pc(h["forward_as_ryplus"][x]["mean"]) for x in A)
            r = " / ".join(pc(h["reversed_as_ryminus"][x]["mean"]) for x in A)
            b = " / ".join(pc(h["direction_balanced"][x]["mean"]) for x in A)
            out.append(f"| {fn} | {sec[s]} | {f} | {r} | {b} | {ci(h['direction_balanced'][C[0]])} |")
    out.append("")
    d = read(OUT / "motion_feature_diagnostic.json")
    out.append("### 표 M-6. 학습 클립 위 feature 변화량 (1 − cosine, 기술 통계)\n")
    out.append("| 지표 | Frozen | GC_v3 | VSR_v3 |")
    out.append("|---|---:|---:|---:|")
    for k, kn in (("pooled_adjacent_distance_stride1", "patch-mean, 인접 프레임(0.17 s)"), ("pooled_adjacent_distance_stride6", "patch-mean, 1.0 s 간격"),
                  ("pooled_random_pair_distance", "patch-mean, 임의 프레임 쌍"), ("cls_adjacent_distance_stride1", "CLS, 인접 프레임"),
                  ("cls_adjacent_distance_stride6", "CLS, 1.0 s 간격"), ("grid_cell_adjacent_distance_stride1", "2×2 grid cell, 인접 프레임"),
                  ("grid_cell_adjacent_distance_stride6", "2×2 grid cell, 1.0 s 간격"), ("grid_cell_random_pair_distance", "2×2 grid cell, 임의 프레임 쌍"),
                  ("grid_between_cell_cosine", "한 프레임 안 cell 간 cosine 유사도")):
        out.append(f"| {kn} | " + " | ".join(f"{d[x][k]:.4f}" for x in A) + " |")
    out.append("")


def extras(out):
    r = read(OUT / "retrieval_reproduction.json")["arms"]
    out.append("### 표 R-5. 기존 toy_map의 재현 (dev 72, 물체 단위 AP를 저장된 값과 대조)\n")
    out.append("| 모델 | 저장된 기존 값 (%) | 재계산, batch 32 (%) | 일치 물체 수 | 재계산, batch 128 (%) | 일치 물체 수 |")
    out.append("|---|---:|---:|---:|---:|---:|")
    for a, name in zip(A, ("Frozen", "GC_v3", "VSR_v3")):
        v = r[a]
        out.append(f"| {name} | {100 * v['stored_mean']:.3f} | {100 * v['batch_32']['recomputed_mean']:.3f} | {v['batch_32']['objects_identical']} / 72 | "
                   f"{100 * v['batch_128']['recomputed_mean']:.3f} | {v['batch_128']['objects_identical']} / 72 |")
    out.append("")
    s = read(OUT / "abo_decay_sensitivity.json")
    ix = [s["cells"].index(c) for c in s["primary_cells"]]
    out.append("### 표 A-7. ABO linear probe의 L2 강도 민감도 (patch-mean, macro accuracy): Frozen (%) 와 GC_v3 − Frozen [95% CI] (%p)\n")
    out.append("| L2 강도 | K=1 | K=4, Δ=5° | K=4, Δ=90° | K=12, Δ=30° | 40개 조건 중 CI가 0 미만인 수 |")
    out.append("|---|---:|---:|---:|---:|---:|")
    for name, m in s["settings"].items():
        label = name.replace("decay=", "고정 ").replace("selected(wide range)", "내부 검증으로 선택 (1e-5 … 1)")
        cells = " | ".join(f"{pc(m[A[0]]['mean'][j])}, {pc(m[C[0]]['mean'][j], True)} [{pc(m[C[0]]['lo'][j], True)}, {pc(m[C[0]]['hi'][j], True)}]" for j in ix)
        out.append(f"| {label} | {cells} | {sum(h < 0 for h in m[C[0]]['hi'])} |")
    out.append("\n선택된 강도(fold 0-4): " + "; ".join(f"{n} " + ", ".join(f"{d:g}" for d in s["chosen_decay"][a]) for a, n in zip(A, ("Frozen", "GC_v3", "VSR_v3"))) + ".\n")


if __name__ == "__main__":
    out = []
    retrieval(out)
    abo(out)
    motion(out)
    extras(out)
    (OUT / "report_tables.md").write_text("\n".join(out))
    print(len(out), "lines")
