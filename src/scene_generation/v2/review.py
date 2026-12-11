"""Portable reviews and strict detector-compatible receipts for resolved subsets."""
import shutil

from ..review import FIELDS, ReviewPending, bundle, decisions
from ..storage import checksum, csv_rows, read_json, write_csv, write_json


def package(cards, output, cfg):
    bundle("scenes", cards, output, cfg["review"])
    html = output / "index.html"
    content = html.read_text(encoding="utf-8")
    content = content.replace("card.querySelector('select').value, reviewer,",
                              "card.querySelector('select').value, card.dataset.reviewer || reviewer,")
    content = content.replace("if (reviewer) document.querySelector('#reviewer').value = reviewer;",
                              "if (reviewer) { card.dataset.reviewer = reviewer; "
                              "document.querySelector('#reviewer').value = reviewer; }")
    (output / "full").mkdir()
    for card in cards:
        ident = card["id"]
        for i, source in enumerate(card["files"]):
            name = f"{ident}_{i}{source.suffix}"
            shutil.copyfile(source, output / "full" / name)
            content = content.replace(f'href="previews/{ident}_{i}.jpg"', f'href="full/{name}"')
    controls = """<nav><label>Species <select id="filterSpecies"><option value="">All</option></select></label>
<label>Issue <select id="filterIssue"><option value="">All</option></select></label>
<label>Sort <select id="sort"><option value="priority">Quality priority</option>
<option value="id">Scene ID</option></select></label>
<button id="rejectShown">Reject visible pending scenes</button><span id="shownCount"></span></nav>"""
    from html import escape
    import json

    meta = {card["id"]: card["filters"] for card in cards}
    payload = json.dumps(meta).replace("<", "\\u003c")
    for card in cards:
        metrics = card["measurements"]
        details = escape(", ".join(f"{key.replace('_', ' ')} {value:.3g}" for key, value in
                                  metrics.items() if isinstance(value, (int, float))))
        title = f"<h2>{card['id']}</h2>"
        content = content.replace(title, title + f"<small>{details}</small>")
    script = """
<style>
article img{max-width:48%;width:48%;height:auto}
article label:has([name="species"]),article label:has([name="ground"]){display:none}
</style>
<script>
const meta = JSON.parse(document.querySelector('#scene-metadata').textContent);
const cards = [...document.querySelectorAll('article')];
const select = id => document.getElementById(id);
for (const card of cards) card.addEventListener('change', () => delete card.dataset.reviewer);
for (const [filter, field] of [['filterSpecies','species'],['filterIssue','flags']]) {
  const values = new Set(Object.values(meta).flatMap(row => row[field]));
  for (const value of [...values].sort()) select(filter).add(new Option(value,value));
}
function view() {
  const species = select('filterSpecies').value, flag = select('filterIssue').value;
  cards.sort((a,b) => select('sort').value === 'id' ? a.dataset.id.localeCompare(b.dataset.id) :
      meta[a.dataset.id].priority - meta[b.dataset.id].priority);
  for (const card of cards) {
    const row = meta[card.dataset.id];
    card.hidden = !!((species && !row.species.includes(species)) || (flag && !row.flags.includes(flag)));
    document.body.append(card);
  }
  select('shownCount').textContent = ' ' + cards.filter(card => !card.hidden).length + ' shown';
}
for (const id of ['filterSpecies','filterIssue','sort']) select(id).onchange = view;
select('rejectShown').onclick = () => {
  const pending = cards.filter(card => !card.hidden && card.querySelector('select').value === 'pending');
  if (pending.length && confirm('Reject ' + pending.length + ' visible pending scenes?')) {
    for (const card of pending) {
      card.querySelector('select').value = 'reject';
      delete card.dataset.reviewer;
    }
  }
};
view();
</script>"""
    html.write_text(content.replace("</nav>", "</nav>"+controls, 1).replace(
        "</body>", f'<script type="application/json" id="scene-metadata">{payload}</script>{script}</body>'),
        encoding="utf-8")


def resolved_subset(bundle_dir, approval_file, output, *, kind="scenes", require_accept=True):
    """Reuse V1's strict decisions parser on just the explicitly resolved rows."""
    if not approval_file.is_file():
        raise ReviewPending(f"Return the reviewed decisions CSV to {approval_file}")
    before = checksum(approval_file)
    available = {row["id"]: row for row in read_json(bundle_dir / "items.json")}
    seen, selected = set(), []
    for row in csv_rows(approval_file, FIELDS):
        ident = row["id"]
        if ident in seen or ident not in available or row["checksum"] != available[ident]["checksum"]:
            raise ValueError(f"Duplicate, foreign or stale decision for {ident}")
        seen.add(ident)
        if row["decision"] != "pending":
            selected.append(row)
    if checksum(approval_file) != before:
        raise ValueError("Approval CSV changed while reading")
    if not selected and require_accept:
        raise ReviewPending("Resolve at least one scene decision before exporting")
    receipt = output / f"review-{kind}"
    receipt.mkdir()
    write_json(receipt / "items.json", [available[row["id"]] for row in selected])
    csv = output / f"{kind}.csv"
    write_csv(csv, selected, FIELDS)
    approvals, _ = decisions(receipt, csv, kind)
    if not approvals and require_accept:
        raise ReviewPending("At least one explicit confirmed acceptance is required")
    return approvals, dict(accepted=len(approvals), rejected=len(selected)-len(approvals),
                           pending=len(available)-len(selected), source_decisions_sha256=before)
