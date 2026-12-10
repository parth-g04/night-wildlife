"""Portable HTML, CSV and contact sheets for explicit artifact-bound review."""
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from .library import validate_ground
from .storage import checksum, csv_rows, digest, read_json, safe_id, write_csv, write_json

FIELDS = ("id", "checksum", "decision", "reviewer", "confirmed", "species", "ground", "notes")
CHECKS = {
    "masks": "Confirm the detector category, one animal, mask boundary, usable visibility, "
             "and proposed IR/RGB style. Enter a fine-grained species only when independently verified.",
    "backgrounds": "Confirm no visible animals, people, vehicles, inappropriate content or inpainting remnants. "
                   "Check sharpness, exposure, proposed IR/RGB style and safe ground. Enter adjusted normalized "
                   "left,top,right,bottom only when needed.",
    "scenes": "Confirm every visible animal identity, mask and box, count, realistic placement, "
              "illumination, occlusion, habitat compatibility and any duplicate or quality flags. "
              "Reject annotation mismatches or implausible habitats.",
    "diffusion": "Compare the original and refinement. Check for additional objects, animal or identity "
                 "changes, mask boundaries, illumination and plausible ground. Reject any mismatch.",
}

HTML_START = r"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Wildlife review</title>
<style>
body{font:16px system-ui;background:#111820;color:#edf3ee;max-width:1200px;margin:auto;padding:24px}
nav{position:sticky;top:0;background:#111820;padding:12px 0} article{border:1px solid #41514d;
border-radius:8px;padding:16px;margin:12px 0} img{max-width:31%;height:auto;vertical-align:top}
label{display:inline-block;margin:6px} input,select,button{padding:6px} a{color:#a0e2c1}
small{display:block;margin:5px 0;overflow-wrap:anywhere}
</style>
<script>
function save() {
  const reviewer = document.querySelector('#reviewer').value.trim();
  if (!reviewer) { alert('Enter the reviewer name or ID.'); return; }
  const quote = value => '"' + String(value).replaceAll('"','""') + '"';
  const header = ['id','checksum','decision','reviewer','confirmed','species','ground','notes'];
  const rows = [...document.querySelectorAll('article')].map(card => [
    card.dataset.id, card.dataset.checksum, card.querySelector('select').value, reviewer,
    card.querySelector('input[type=checkbox]').checked ? 'yes' : '',
    ...['species','ground','notes'].map(field => card.querySelector('[name=' + field + ']').value)
  ]);
  const csv = [header,...rows].map(row => row.map(quote).join(',')).join('\r\n');
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([csv], {type:'text/csv;charset=utf-8'}));
  link.download = document.body.dataset.file; link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
function load(input) {
  const file = input.files[0];
  if (!file) return;
  file.text().then(data => {
    const cards = new Map([...document.querySelectorAll('article')].map(card => [card.dataset.id,card]));
    const clean = data.replace(/^\uFEFF/,'');
    const rows = []; let row = [], field = '', quoted = false;
    for (let i=0; i<clean.length; i++) {
      const c = clean[i];
      if (c === '"') {
        if (quoted && clean[i+1] === '"') { field += '"'; i++; }
        else quoted = !quoted;
      } else if (!quoted && c === ',') { row.push(field); field = ''; }
      else if (!quoted && (c === '\r' || c === '\n')) {
        if (c === '\r' && clean[i+1] === '\n') i++;
        row.push(field); rows.push(row); row = []; field = '';
      } else field += c;
    }
    if (row.length || field) { row.push(field); rows.push(row); }
    const header = rows.shift();
    if (!header || header.join(',') !== 'id,checksum,decision,reviewer,confirmed,species,ground,notes') {
      alert('Invalid decision CSV header.'); return;
    }
    for (const [id,hash,decision,reviewer,confirmed,species,ground,notes] of rows) {
      const card = cards.get(id);
      if (!card || card.dataset.checksum !== hash) continue;
      card.querySelector('select').value = decision;
      card.querySelector('input[type=checkbox]').checked = confirmed === 'yes';
      for (const [name,value] of Object.entries({species,ground,notes})) {
        card.querySelector('[name=' + name + ']').value = value || '';
      }
      if (reviewer) document.querySelector('#reviewer').value = reviewer;
    }
  });
}
</script>
"""


class ReviewPending(ValueError):
    """The current artifact set needs explicit human decisions."""


def bundle(kind, cards, output, settings):
    thumbs = output / "thumbs"
    thumbs.mkdir()
    (output / "previews").mkdir()
    rows, markup, sheet_cells = [], [], []
    for card in cards:
        item_id = safe_id(card["id"])
        images = []
        for number, path in enumerate(card["files"]):
            thumb = f"thumbs/{item_id}_{number}.jpg"
            large = f"previews/{item_id}_{number}.jpg"
            with Image.open(path) as image:
                preview = image.convert("RGB")
                preview.thumbnail((1100, 1100))
                preview.save(output / large, quality=90)
                preview.thumbnail((settings["thumbnail_size"],) * 2)
                preview.save(output / thumb, quality=88)
            images.append((thumb, large))
        hashes = [checksum(path) for path in card.get("bound", card["files"])]
        token = digest([kind, item_id, card["record"], hashes])
        rows.append(dict.fromkeys(FIELDS, "") | {"id": item_id, "checksum": token, "decision": "pending"})
        description = escape(card["description"])
        image_html = "".join(f'<a href="{large}"><img loading="lazy" alt="Review image {i + 1}" src="{small}"></a>'
                             for i, (small, large) in enumerate(images))
        markup.append(f'<article data-id="{item_id}" data-checksum="{token}"><h2>{item_id}</h2>'
                      f'<p>{description}</p>{image_html}<br><label>Decision <select>'
                      '<option>pending</option><option>accept</option><option>reject</option></select></label>'
                      '<label><input type="checkbox"> Confirm all checks</label>'
                      '<label>Verified species <input name="species"></label>'
                      '<label>Ground rectangle <input name="ground"></label>'
                      '<label>Notes <input name="notes"></label></article>')
        sheet_cells.append((item_id, card["description"], images[-1][0]))
    write_csv(output / "template.csv", rows, FIELDS)
    write_json(output / "items.json", rows)
    filename = f"{kind}.csv"
    sheet_count = contact_sheets(output, sheet_cells, settings["page_size"])
    sheet_links = " ".join(f'<a href="sheet_{p:03d}.jpg">Sheet {p}</a>'
                           for p in range(1, sheet_count + 1))
    (output / "index.html").write_text(
        HTML_START + f'<body data-file="{filename}"><h1>{kind.title()} review</h1>'
        f'<p>{escape(CHECKS[kind])}</p><p>{len(rows)} candidates</p>'
        '<nav><label>Reviewer <input id="reviewer"></label><button onclick="save()">Export decisions CSV</button>'
        '<label>Resume from CSV <input type="file" accept=".csv" onchange="load(this)"></label>'
        f' <a href="template.csv">CSV template</a> {sheet_links}</nav>' + "".join(markup) + "</body>",
        encoding="utf-8")


def contact_sheets(output, cells, page_size):
    pages = 0
    for start in range(0, len(cells), page_size):
        page = cells[start:start + page_size]
        sheet = Image.new("RGB", (900, 222 * ((len(page) + 2) // 3)), "#141b21")
        draw = ImageDraw.Draw(sheet)
        for number, (item_id, description, thumb) in enumerate(page):
            x, y = (number % 3) * 300, (number // 3) * 222
            with Image.open(output / thumb) as image:
                preview = ImageOps.contain(image, (290, 172))
                sheet.paste(preview, (x + (300 - preview.width) // 2, y + 3))
            draw.text((x + 5, y + 178), item_id, fill="white")
            draw.text((x + 5, y + 195), description[:45].encode("ascii", "replace").decode(), fill="white")
        pages += 1
        sheet.save(output / f"sheet_{pages:03d}.jpg", quality=88)
    return pages


def decisions(bundle_dir, approval_file, kind):
    items = {row["id"]: row["checksum"] for row in read_json(bundle_dir / "items.json")}
    if not items:
        return {}, None
    if not approval_file.is_file():
        raise ReviewPending(f"Review {bundle_dir / 'index.html'} and return decisions to {approval_file}")
    before = checksum(approval_file)
    accepted, seen, pending = {}, set(), set()
    for row in csv_rows(approval_file, FIELDS):
        key = row["id"]
        if key in seen or items.get(key) != row["checksum"]:
            raise ValueError(f"Duplicate, foreign, or stale decision checksum for {key}")
        seen.add(key)
        choice = row["decision"]
        if choice not in {"pending", "accept", "reject"}:
            raise ValueError(f"Invalid review decision for {key}: {choice}")
        if choice == "pending":
            pending.add(key)
            continue
        if not row["reviewer"] or (choice == "accept" and row["confirmed"] != "yes"):
            raise ValueError(f"Every decision needs a reviewer and every acceptance needs confirmation: {key}")
        if choice == "accept":
            if row["ground"]:
                if kind != "backgrounds":
                    raise ValueError(f"Ground override is only valid for backgrounds: {key}")
                row["ground"] = validate_ground([float(value) for value in row["ground"].split(",")])
            if row["species"] and kind != "masks":
                raise ValueError(f"Species is only valid on animal mask decisions: {key}")
            accepted[key] = row
    if checksum(approval_file) != before:
        raise ValueError(f"Approval CSV changed while reading: {approval_file}")
    unresolved = (items.keys() - seen) | pending
    if unresolved:
        raise ReviewPending(f"{len(unresolved)} pending decisions in {approval_file}")
    return accepted, before
