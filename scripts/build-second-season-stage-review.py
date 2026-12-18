"""Build a standalone blind web review page directly from 2nd-season YOLO labels."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

HTML_TEMPLATE = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'self' data: blob:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'">
<title>2작기 양상추 단계 독립 검수 (블라인드)</title>
<style>
:root{font:15px/1.6 'Malgun Gothic',system-ui,sans-serif;color:#183b2a;background:#f3f6f0}*{box-sizing:border-box}body{margin:0;padding:24px}
header,nav{max-width:1420px;margin:auto}h1{font-size:25px;margin:0 0 8px}
aside{background:#fff7e8;border-left:4px solid #c68c34;padding:12px 16px;border-radius:6px;font-size:14px}
.toolbar{position:sticky;top:0;background:#f3f6f0f5;padding:12px 0;z-index:2;border-bottom:1px solid #d9e4d4;display:flex;gap:12px;flex-wrap:wrap;align-items:center}
button{background:#286248;color:white;border:0;border-radius:6px;padding:9px 15px;font:inherit;cursor:pointer}
.toolbar label{margin-left:auto}.toolbar select{display:inline-block;width:auto;margin:0}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:18px;max-width:1420px;margin:20px auto}
article{background:white;border:1px solid #dfe8db;border-radius:10px;padding:16px}
article.done{border-color:#7bb393;background:#fbfdfb}
h2{font-size:17px;margin:0 0 10px;display:flex;justify-content:space-between;align-items:center}
img{width:100%;height:280px;object-fit:contain;background:#fafbf8;border-radius:4px}
a{color:#246448;font-size:13px;display:inline-block;margin:6px 0 8px}
label{display:block;font-weight:600;margin-top:8px;font-size:13px}
select,input{display:block;width:100%;padding:8px 10px;font:inherit;border:1px solid #cbd7c7;border-radius:5px;margin:4px 0 8px}
.row2{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.pending{color:#967132;font-size:13px;font-weight:600}.confirmed{color:#2a7046;font-size:13px;font-weight:600}
[hidden]{display:none!important}.saved{font-size:12px;color:#70806f}.count{font-weight:600;font-size:14px}
</style>
<header>
  <h1>2작기 양상추 독립 단계 검수 (블라인드)</h1>
  <aside>
    <b>VG (생장기)</b>: 방사형 퍼짐, 정중앙 어린잎이 위로 서지 않고 옆으로 누움.<br>
    <b>HI (결구개시기)</b>: 중앙 속잎이 위로 직립하고 안쪽으로 오목한 컵 모양·심 형성 시작.<br>
    <b>HE (결구비대기)</b>: 중앙 결구가 빈틈없이 밀집, 밝은 연두색(노란빛 녹색)과 단단한 공 모양 볼륨감.<br>
    <b>판정 유보(UNSURE)</b>: 중심 50% 이상 가림·강한 그림자/과노출·초점 불량 시 유보 선택.
  </aside>
</header>
<nav class="toolbar">
  <button id="save">검수 결과 CSV 저장</button>
  <span id="progress" class="count">확인 완료 0 / {{TOTAL}}</span>
  <span id="storage" class="saved"></span>
  <label>표시
    <select id="filter">
      <option value="all">전체</option>
      <option value="pending">확인 대기</option>
      <option value="confirmed">확인 완료</option>
    </select>
  </label>
</nav>
<main>{{CARDS}}</main>
<script>
const DATA={{PAYLOAD}};
const STAGES=['VG','HI','HE','UNSURE'];
const ANGLES=['top_down','oblique'];
const QUALITIES=['clear','clipped_or_occluded'];
const state=Object.fromEntries(DATA.items.map(x=>[x.review_id,{stage:'',angle:'',quality:'',note:'',confirmed:false}]));
const storageKey='lettuce-s2-blind-stage-review-v1:'+DATA.dataset_id;
try{
  const stored=JSON.parse(localStorage.getItem(storageKey)||'null');
  if(stored&&stored.dataset_id===DATA.dataset_id){
    for(const id of Object.keys(state)){
      const s=stored.state?.[id];
      if(!s)continue;
      state[id]={
        stage:STAGES.includes(s.stage)?s.stage:'',
        angle:ANGLES.includes(s.angle)?s.angle:'',
        quality:QUALITIES.includes(s.quality)?s.quality:'',
        note:typeof s.note==='string'?s.note:'',
        confirmed:s.confirmed===true&&STAGES.includes(s.stage)&&ANGLES.includes(s.angle)&&QUALITIES.includes(s.quality)
      };
    }
  }
}catch{}
function saveLocal(){
  try{
    localStorage.setItem(storageKey,JSON.stringify({dataset_id:DATA.dataset_id,state}));
    document.getElementById('storage').textContent='브라우저 임시 저장됨 · 완료 후 CSV 저장';
  }catch{
    document.getElementById('storage').textContent='임시 저장 불가 · CSV로 저장해 주세요.';
  }
}
function applyFilter(){
  const mode=document.getElementById('filter').value;
  for(const item of DATA.items){
    const s=state[item.review_id];
    document.getElementById(item.review_id).hidden=(mode==='pending'&&s.confirmed)||(mode==='confirmed'&&!s.confirmed);
  }
}
function paint(id){
  const s=state[id], card=document.getElementById(id);
  card.querySelector(`[data-stage="${id}"]`).value=s.stage;
  card.querySelector(`[data-angle="${id}"]`).value=s.angle;
  card.querySelector(`[data-quality="${id}"]`).value=s.quality;
  card.querySelector(`[data-note="${id}"]`).value=s.note;
  const st=card.querySelector(`[data-status="${id}"]`);
  st.textContent=s.confirmed?(s.stage==='UNSURE'?'유보 확인됨':'확인 완료'):'확인 대기';
  st.className=s.confirmed?'confirmed':'pending';
  card.classList.toggle('done',s.confirmed);
}
function progress(){
  const list=Object.values(state);
  const done=list.filter(x=>x.confirmed);
  const c={VG:0,HI:0,HE:0,UNSURE:0};
  for(const x of done)c[x.stage]++;
  document.getElementById('progress').textContent=`확인 ${done.length}/${list.length} · VG ${c.VG} · HI ${c.HI} · HE ${c.HE} · 유보 ${c.UNSURE}`;
  applyFilter();
}
for(const item of DATA.items){
  const id=item.review_id;
  paint(id);
  const bind=(sel,key)=>{
    document.querySelector(sel).onchange=e=>{state[id][key]=e.target.value;state[id].confirmed=false;paint(id);progress();saveLocal();};
  };
  bind(`[data-stage="${id}"]`,'stage');
  bind(`[data-angle="${id}"]`,'angle');
  bind(`[data-quality="${id}"]`,'quality');
  document.querySelector(`[data-note="${id}"]`).oninput=e=>{state[id].note=e.target.value;state[id].confirmed=false;paint(id);progress();saveLocal();};
  document.querySelector(`[data-confirm="${id}"]`).onclick=()=>{
    const s=state[id];
    if(!STAGES.includes(s.stage)||!ANGLES.includes(s.angle)||!QUALITIES.includes(s.quality)){
      alert('관찰 단계, 촬영 시점, 개체 품질을 모두 선택해 주세요.');
      return;
    }
    s.confirmed=true;paint(id);progress();saveLocal();
  };
}
document.getElementById('save').onclick=()=>{
  const rows=DATA.items.map(item=>{
    const s=state[item.review_id];
    return {
      dataset_id:DATA.dataset_id, review_id:item.review_id, season_id:'2nd',
      observed_stage:s.confirmed?s.stage:'', view_angle:s.confirmed?s.angle:'',
      crop_quality:s.confirmed?s.quality:'', human_confirmed:String(s.confirmed),
      review_status:s.confirmed?(s.stage==='UNSURE'?'human_confirmed_unsure':'human_confirmed'):'pending',
      note:s.note
    };
  });
  const fields=Object.keys(rows[0]);
  const q=x=>'"'+String(x??'').replaceAll('"','""')+'"';
  const csv='\\ufeff'+[fields,...rows.map(r=>fields.map(f=>r[f]))].map(r=>r.map(q).join(',')).join('\\r\\n');
  const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a');a.href=url;a.download='s2-stage-review-'+DATA.dataset_id.slice(0,8)+'.csv';a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
};
document.getElementById('filter').onchange=applyFilter;
progress();
</script></html>
"""


def stable_rank(key: str, seed: str) -> bytes:
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def polygon_area(pts: list[tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def parse_yolo_polygons(label_path: Path, width: int, height: int) -> list[dict]:
    polys = []
    for line_idx, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines()):
        parts = raw.strip().split()
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
            continue
        coords = list(map(float, parts[1:]))
        pts = [(max(0.0, min(width, coords[i] * width)), max(0.0, min(height, coords[i + 1] * height)))
               for i in range(0, len(coords), 2)]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        w, h = x2 - x1, y2 - y1
        area = polygon_area(pts)
        if min(w, h) < 60 or area < 1500 or (area / (width * height)) > 0.5:
            continue
        polys.append({
            "line_index": line_idx,
            "pts": pts,
            "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
            "area_px": round(area, 1),
        })
    return polys


def build_review(
    yolo_dir: Path,
    season2_dir: Path,
    out_dir: Path,
    target_count: int = 170,
    max_per_photo: int = 2,
    seed: str = "2nd-stage-eval-v1",
) -> dict:
    if out_dir.exists():
        raise ValueError(f"출력 폴더가 이미 있습니다: {out_dir} (기존 작업 보호를 위해 새 폴더명을 지정하세요)")

    # 2작기 원본에서 파일명과 날짜(YYYYMMDD) 수집
    s2_stem_to_date: dict[str, str] = {}
    s2_dates: set[str] = set()
    for p in season2_dir.rglob("*"):
        if p.is_dir() and re.fullmatch(r"20\d{6}", p.name):
            s2_dates.add(p.name)
        elif p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            parent_date = p.parent.name if re.fullmatch(r"20\d{6}", p.parent.name) else ""
            m = re.search(r"(20\d{6})", p.stem)
            d = parent_date or (m.group(1) if m else "unknown")
            s2_stem_to_date[p.stem] = d
            if re.fullmatch(r"20\d{6}", d):
                s2_dates.add(d)

    if not s2_stem_to_date and not s2_dates:
        raise ValueError(f"2작기 원본 사진을 찾지 못했습니다: {season2_dir}")

    # YOLO 폴더에서 2작기 이미지·라벨 쌍 찾기
    images_root = yolo_dir / "images"
    labels_root = yolo_dir / "labels"
    by_date: dict[str, list[tuple[Path, Path]]] = defaultdict(list)

    for img_path in images_root.rglob("*"):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = img_path.relative_to(images_root)
        lbl_path = (labels_root / rel).with_suffix(".txt")
        if not lbl_path.is_file():
            continue

        cap_date = s2_stem_to_date.get(img_path.stem)
        if not cap_date:
            m = re.search(r"(20\d{6})", img_path.stem)
            if m and m.group(1) in s2_dates:
                cap_date = m.group(1)
        if not cap_date:
            continue
        by_date[cap_date].append((img_path, lbl_path))

    dates = sorted(by_date.keys())
    if not dates:
        raise ValueError("YOLO 라벨 폴더에서 2작기와 일치하는 이미지를 찾지 못했습니다.")

    for d in dates:
        by_date[d].sort(key=lambda pair: stable_rank(pair[0].stem, seed))

    selected: list[tuple[str, Path, Path, dict]] = []
    cursors = {d: 0 for d in dates}

    while len(selected) < target_count:
        progressed = False
        for d in dates:
            if len(selected) >= target_count:
                break
            photos = by_date[d]
            while cursors[d] < len(photos):
                img_path, lbl_path = photos[cursors[d]]
                cursors[d] += 1
                with Image.open(img_path) as im:
                    width, height = im.size
                polys = parse_yolo_polygons(lbl_path, width, height)
                if not polys:
                    continue
                polys.sort(key=lambda p: stable_rank(f"{img_path.stem}:{p['line_index']}", seed))
                picked = 0
                for poly in polys:
                    selected.append((d, img_path, lbl_path, poly))
                    picked += 1
                    progressed = True
                    if picked >= max_per_photo or len(selected) >= target_count:
                        break
                if picked > 0:
                    break
        if not progressed:
            break

    # 검수 시 날짜 순서 편향 방지를 위해 결정론적 셔플
    selected.sort(key=lambda x: stable_rank(f"{x[1].stem}:{x[3]['line_index']}", seed + ":order"))

    (out_dir / "crops").mkdir(parents=True)
    (out_dir / "contexts").mkdir()

    mapping_rows, html_items, cards = [], [], []
    image_hashes: dict[Path, str] = {}

    for idx, (cap_date, img_path, lbl_path, poly) in enumerate(selected, 1):
        rid = f"s2_{idx:03d}"
        if img_path not in image_hashes:
            image_hashes[img_path] = sha256_file(img_path)

        with Image.open(img_path) as raw:
            image = raw.convert("RGB")
        width, height = image.size
        x, y, w, h = poly["bbox"]
        pad = max(20, round(max(w, h) * 0.18))
        bounds = (max(0, int(x - pad)), max(0, int(y - pad)), min(width, int(x + w + pad)), min(height, int(y + h + pad)))

        crop = image.crop(bounds)
        crop.thumbnail((520, 520))
        sx_c = crop.width / max(1, bounds[2] - bounds[0])
        sy_c = crop.height / max(1, bounds[3] - bounds[1])
        scaled_pts = [((px - bounds[0]) * sx_c, (py - bounds[1]) * sy_c) for px, py in poly["pts"]]
        draw_c = ImageDraw.Draw(crop)
        draw_c.line(scaled_pts + [scaled_pts[0]], fill=(210, 30, 160), width=3)
        crop_path = out_dir / "crops" / f"{rid}.jpg"
        crop.save(crop_path, quality=94)

        ctx = image.copy()
        ctx.thumbnail((1280, 960))
        draw = ImageDraw.Draw(ctx)
        sx, sy = ctx.width / width, ctx.height / height
        draw.rectangle((x * sx, y * sy, (x + w) * sx, (y + h) * sy), outline=(210, 30, 160), width=4)
        draw.text((x * sx, max(0, y * sy - 16)), rid, fill=(210, 30, 160), stroke_fill="white", stroke_width=1)
        ctx_path = out_dir / "contexts" / f"{rid}.jpg"
        ctx.save(ctx_path, quality=90)

        mapping_rows.append({
            "review_id": rid,
            "season_id": "2nd",
            "image_id": img_path.stem,
            "capture_date": cap_date,
            "yolo_label_line": poly["line_index"],
            "bbox": json.dumps(poly["bbox"]),
            "area_px": poly["area_px"],
            "source_image_path": str(img_path),
            "source_label_path": str(lbl_path),
            "source_sha256": image_hashes[img_path],
            "crop_sha256": sha256_file(crop_path),
            "context_sha256": sha256_file(ctx_path),
        })
        html_items.append({"review_id": rid})
        cards.append(
            f'<article id="{rid}"><h2><span>{rid}</span><span data-status="{rid}" class="pending">확인 대기</span></h2>'
            f'<img src="crops/{rid}.jpg" alt="{rid}"><a href="contexts/{rid}.jpg" target="_blank" rel="noopener">전체 사진에서 위치 보기</a>'
            f'<label>관찰 단계<select data-stage="{rid}">'
            f'<option value="">선택</option><option value="VG">VG · 생장기</option><option value="HI">HI · 결구개시기</option>'
            f'<option value="HE">HE · 결구비대기</option><option value="UNSURE">UNSURE · 판정 유보</option></select></label>'
            f'<div class="row2">'
            f'<label>촬영 시점<select data-angle="{rid}"><option value="">선택</option><option value="top_down">탑다운 (수직)</option><option value="oblique">사선 (측면)</option></select></label>'
            f'<label>개체 품질<select data-quality="{rid}"><option value="">선택</option><option value="clear">양호 (중심 보임)</option><option value="clipped_or_occluded">잘림·가림</option></select></label>'
            f'</div>'
            f'<label>메모 (선택)<input data-note="{rid}" placeholder="특이사항 입력"></label>'
            f'<button data-confirm="{rid}">이 판정 확인</button></article>'
        )

    dataset_id = hashlib.sha256(
        json.dumps(mapping_rows, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    with (out_dir / "source_mapping.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(mapping_rows[0].keys()))
        writer.writeheader()
        writer.writerows(mapping_rows)

    payload = json.dumps({"dataset_id": dataset_id, "items": html_items}, ensure_ascii=False).replace("<", "\\u003c")
    html_doc = (
        HTML_TEMPLATE.replace("{{CARDS}}", "".join(cards))
        .replace("{{PAYLOAD}}", payload)
        .replace("{{TOTAL}}", str(len(html_items)))
    )
    (out_dir / "index.html").write_text(html_doc, encoding="utf-8")

    summary = {
        "schema_version": "1.0",
        "purpose": "second_season_blind_stage_evaluation",
        "dataset_id": dataset_id,
        "items": len(mapping_rows),
        "unique_photos": len(image_hashes),
        "unique_dates": len({r["capture_date"] for r in mapping_rows}),
        "yolo_dir": str(yolo_dir.resolve()),
        "season2_dir": str(season2_dir.resolve()),
    }
    (out_dir / "selection-report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--yolo-dir", type=Path, default=Path(r"..\..\어노테이션\lettuce_yolo_seg_clean"))
    p.add_argument("--season2-dir", type=Path, default=Path(r"..\..\양상추 2작기\인공지능.v1"))
    p.add_argument("--out-dir", type=Path, default=Path(r"runs\stage-eval-2nd-review"))
    p.add_argument("--target-count", type=int, default=170)
    p.add_argument("--max-per-photo", type=int, default=2)
    p.add_argument("--seed", default="2nd-stage-eval-v1")
    args = p.parse_args()
    print(json.dumps(build_review(args.yolo_dir, args.season2_dir, args.out_dir, args.target_count, args.max_per_photo, args.seed), ensure_ascii=False))


if __name__ == "__main__":
    main()