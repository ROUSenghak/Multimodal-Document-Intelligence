"""Where do the income statement and the fiscal-year definition rank for fiscal-year questions? (GPU, no model call)"""
import json, re, shutil, sys
from pathlib import Path
REPO = Path("/home/onyxia/work/Multimodal-Document-Intelligence"); sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(Path(__file__).parent))
from visualdoc.app import B1App
from visualdoc.visual_index import ColQwen2Encoder
import fiscal_key as fk
W = Path(__file__).parent / "probe_data"; shutil.rmtree(W, ignore_errors=True); (W / "encoder_work").mkdir(parents=True)
shutil.copy(REPO / "data/cache/demo/encoder_work/weights_check.json", W / "encoder_work")
app = B1App(data_dir=W, encoder=ColQwen2Encoder(work_dir=W / "encoder_work", device="cuda", condition="cuda-torch2.14"))
filings = {"bootbarn_fy2025_10k": ("Boot Barn", "2025"), "gap_fy2024_ars": ("Gap", "2024"), "macys_fy2024_10k": ("Macy's", "2024"),
           "signet_fy2025_ar": ("Signet", "2025"), "starbucks_fy2024_ar": ("Starbucks", "2024"), "torrid_fy2024_ar": ("Torrid", "2024")}
out = []
for name, (company, year) in filings.items():
    doc = app.open_document(REPO / "data/external/fiscal_dev/pdfs" / f"{name}.pdf")
    app.build_visual_index(doc)
    texts = app.page_texts(doc)
    stmt = [p for p, t in texts.items() if re.search(r"CONSOLIDATED STATEMENTS? OF (OPERATIONS|INCOME|EARNINGS)", t)
            and re.search(r"Net (sales|revenues?)|Total (net )?revenues?", t) and len(re.findall(r"\d{1,3},\d{3}", t)) > 20]
    defs = sorted({p for p, _ in fk.fiscal_key(texts, limit=5)})
    for q in (f"What were {company}'s net sales in fiscal {year}?", f"What was {company}'s net income in fiscal {year}?",
              f"What was {company}'s operating income in fiscal year {year}?"):
        ranking = [p for p, _ in app.visual_retriever(doc).rank(q)]
        rank = lambda pages: min((ranking.index(p) + 1 for p in pages if p in ranking), default=None)
        out.append({"filing": name, "question": q, "statement_rank": rank(stmt), "definition_rank": rank(defs),
                    "statement_pages": stmt, "definition_pages": defs})
        print(json.dumps(out[-1]))
json.dump(out, open(Path(__file__).parent / "retrieval_probe.json", "w"), indent=1)
