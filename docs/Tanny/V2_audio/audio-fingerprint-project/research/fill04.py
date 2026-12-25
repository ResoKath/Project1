"""python fill04.py <holdout json> <dev json>    puts the measured numbers into 02_template.md and 04_template.md -> ../02_proposal.md and ../04_method_and_results.md"""
import json, math, re, sys
from pathlib import Path
R = Path(__file__).resolve().parent; H, V = (json.load(open(f)) for f in sys.argv[1:3])
WAIT = "กำลังรัน"
ROWS = [("npc|self", "**ของเรา**", "ไม่ต้อง"), ("trip|self", "triplet + กฎตัดสินของเรา", "ไม่ต้อง"), ("nce|self", "InfoNCE + กฎตัดสินของเรา", "ไม่ต้อง"), ("white|self", "ไม่ฝึก AI + กฎตัดสินของเรา", "ไม่ต้อง"),
        ("trip|tnorm@1%", "triplet + t-norm", "ต้อง"), ("trip|sim@1%", "triplet + similarity", "ต้อง"), ("nce|tnorm@1%", "InfoNCE + t-norm", "ต้อง"), ("nce|sim@1%", "InfoNCE + similarity", "ต้อง"),
        ("audfprint+|count@1%", "audfprint+ (ค้นความเร็วและคีย์เท่าเรา)", "ต้อง"), ("audfprint|count@1%", "audfprint ตามที่แจกมา", "ต้อง")]
pc = lambda v: f"{100 * v:.1f}%"
ok = lambda r: r is not None and not math.isnan(r["mean"])


def row(k, name, cells): return f"| {name} | " + " | ".join(cells) + " |"


def main_table(sec, rows=ROWS):
    out = ["| วิธี | เจอ | SD | สภาพแย่สุด | แจ้งผิดต่อไฟล์ | ค่ากลาง [Q1–Q3] | ต้องจูนเกณฑ์ |", "|---|---|---|---|---|---|---|"]
    for k, n, tune in rows:
        r = H.get(f"{k}|{sec}")
        if not ok(r): out.append(row(k, n, [WAIT] * 5 + [tune])); continue
        s = sorted(r["per_set"]); q = lambda p: s[int(p * 4)]                       # 5 sets: the quartiles are the 2nd, 3rd and 4th values
        out.append(row(k, n, [pc(r["mean"]), f"{r['sd']:.3f}", f"{100 * r['worst']:.0f}%", f"{r['false_per_recording']:.2f}", f"{100 * q(.5):.1f} [{100 * q(.25):.1f}–{100 * q(.75):.1f}]", tune]))
    return "\n".join(out)


def head():
    out = ["| วิธี | เจอ 6 วิ | SD | แจ้งผิด | เจอ 3 วิ | SD | แจ้งผิด | ต้องจูนเกณฑ์ |", "|---|---|---|---|---|---|---|---|"]
    for k, n, tune in [ROWS[i] for i in (0, 1, 2, 4, 5, 8)]:
        c = []
        for sec in "63": r = H.get(f"{k}|{sec}"); c += [pc(r["mean"]), f"{r['sd']:.3f}", f"{r['false_per_recording']:.2f}"] if ok(r) else [WAIT] * 3
        out.append(row(k, n, c + [tune]))
    return "\n".join(out)


def conds(sec):
    cs = list(H[f"npc|self|{sec}"]["cond"]); out = ["| วิธี | " + " | ".join(cs) + " |", "|---" * (len(cs) + 1) + "|"]
    for k, n, _ in ROWS:
        r = H.get(f"{k}|{sec}"); out.append(row(k, n, [f"{100 * r['cond'][c]:.0f}" for c in cs] if ok(r) else [WAIT] * len(cs)))
    return "\n".join(out)


def drift():
    out = ["| วิธี | 6 วินาที | 3 วินาที |", "|---|---|---|"]
    for k, n, _ in ROWS:
        if k in ("nce|self", "white|self", "trip|self"): continue
        c = []
        for sec in "63": a, b = V.get(f"{k}|{sec}"), H.get(f"{k}|{sec}"); c.append(f"{a['false_per_recording']:.2f} → {b['false_per_recording']:.2f}" if ok(a) and ok(b) else WAIT)
        out.append(row(k, n, c))
    return "\n".join(out)


def promise():
    A = ["0.1", "0.3", "1", "3", "10"]; out = ["| โมเดล | ความยาว | " + " | ".join(f"สัญญา {a}" for a in A) + " |", "|---" * 7 + "|"]
    for g, n in (("npc", "**ของเรา**"), ("trip", "triplet"), ("nce", "InfoNCE"), ("white", "ไม่ฝึก AI")):
        for sec in "63": r = H[f"promise|{g}|{sec}"]; out.append(f"| {n} | {sec} วินาที | " + " | ".join(f"{r[a][0]:.2f}" for a in A) + " |")
    return "\n".join(out)


def form():
    out = ["| ฝึกด้วย | แจ้งผิด 6 วิ | แจ้งผิด 3 วิ | เจอ 3 วิ |", "|---|---|---|---|"]
    for g, n in (("npc", "**loss ของเรา**"), ("nce", "InfoNCE"), ("trip", "triplet"), ("white", "ไม่ฝึก")): a, b = H[f"{g}|formula|6"], H[f"{g}|formula|3"]; out.append(f"| {n} | {a['false_per_recording']:.2f} | {b['false_per_recording']:.2f} | {pc(b['mean'])} |")
    return "\n".join(out)


def sets():
    out = ["| ชุดเพลง | 1 | 2 | 3 | 4 | 5 | เฉลี่ย |", "|---|---|---|---|---|---|---|"]
    for k, n in (("npc|self|3", "**ของเรา**"), ("trip|self|3", "triplet"), ("nce|self|3", "InfoNCE")): p = H[k]["per_set"]; out.append(f"| {n} | " + " | ".join(f"{100 * v:.1f}" for v in p) + f" | {100 * sum(p) / 5:.1f} |")
    return "\n".join(out)


def refs(t):
    """@n lines are the reference list; every [Rn] in the text becomes a link to that work"""
    U = {int(n): re.search(r"https?://\S+", l).group(0) for n, l in re.findall(r"^@(\d+) (.*)$", t, re.M)}; body = {int(n) for n in re.findall(r"\[R(\d+)\]", t)}
    assert not U or (body == set(U) and sorted(U) == list(range(1, len(U) + 1))), (body ^ set(U)); t = re.sub(r"^@(\d+) (.*?)(https?://\S+)$", lambda m: f"- **R{m[1]}** {m[2]}[{m[3]}]({m[3]})", t, flags=re.M)
    return re.sub(r"\[R(\d+)\]", lambda m: f"[[R{m[1]}]]({U[int(m[1])]})" if U else m[0], t)


done = ok(H.get("audfprint+|count@1%|3")) and ok(H.get("audfprint+|count@1%|6")); V6 = dict(STATUS="ผลครบทุกวิธีแล้ว" if done else "แถว audfprint ยังรันอยู่ ผลอื่นครบแล้ว", HEAD=head(), T3=main_table("3"), T6=main_table("6"), C3=conds("3"), DRIFT=drift(), PROMISE=promise(), FORM=form(), SETS=sets())
for src, dst in (("04_template.md", "04_method_and_results.md"), ("02_template.md", "02_proposal.md")):
    t = (R / src).read_text(encoding="utf-8")
    for k, v in V6.items(): t = t.replace("{{" + k + "}}", v)
    t = refs(t); assert "{{" not in t; (R.parent / dst).write_text(t, encoding="utf-8", newline="\n"); print("written", dst, len(t), "characters; audfprint complete:", done)
