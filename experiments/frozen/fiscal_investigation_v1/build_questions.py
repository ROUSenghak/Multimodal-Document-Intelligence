"""fiscal_dev_v1 questions: golds from statement rows (page, row, column), verified against the page text (or OCR)."""
import json, re, sys
from decimal import Decimal as D, ROUND_HALF_UP
REPO = "/home/onyxia/work/Multimodal-Document-Intelligence"; sys.path.insert(0, REPO + "/src")
import pymupdf
from visualdoc.documents import get_page, page_text

def r(x, p): return str(D(x).quantize(D(1).scaleb(-p), rounding=ROUND_HALF_UP))
def growth(a, b): return r((D(a) / D(b) - 1) * 100, 1) + "%"
Q = []
def q(doc, kind, risk, question, answer, page, row=None, col=None, pages=None, check=None):
    Q.append({"id": f"{doc.split('_')[0]}-{sum(1 for x in Q if x['doc'] == doc) + 1}", "doc": doc, "type": kind, "at_risk": risk,
              "question": question, "answer": answer, "evidence_pages": pages or [page],
              "verify": check or [{"page": page, "row": row, "column": col, "value": answer}]})
def rows(doc, page, row, col0, col1):  # for computed answers: the two operands
    return [{"page": page, "row": row, "column": col0}, {"page": page, "row": row, "column": col1}]

# Boot Barn: names fiscal years by their end year (fiscal 2025 ended March 29, 2025); headers 2025 2024: no conflict.
b = "bootbarn_fy2025_10k"
q(b, "income", False, "What were Boot Barn's net sales in fiscal 2025, in thousands of dollars?", "1,911,104", 46, "Net sales", 0)
q(b, "income", False, "What was Boot Barn's net income in fiscal 2024, in thousands of dollars?", "146,996", 46, "Net income", 1)
q(b, "balance", False, "What were Boot Barn's total assets at the end of fiscal 2025, in thousands of dollars?", "2,018,021", 58, "Total assets", 0)
q(b, "balance", False, "What were Boot Barn's inventories at the end of fiscal 2024, in thousands of dollars?", "599,120", 58, "Inventories", 1)
q(b, "computation", False, "By what percentage did Boot Barn's net sales grow from fiscal 2024 to fiscal 2025, rounded to one decimal?",
  growth(1911104, 1667009), 46, check=rows(b, 46, "Net sales", 0, 1))
q(b, "control", False, "What were Boot Barn's total assets as of March 29, 2025, in thousands of dollars?", "2,018,021", 58, "Total assets", 0)
# Clorox: fiscal year ends June 30; "fiscal 2024" ended June 30, 2024; headers 2024 2023.
c = "clorox_fy2024_ar"
q(c, "income", False, "What were Clorox's net sales in fiscal year 2024, in millions of dollars?", "7,093", 28, "Net sales", 0)
q(c, "income", False, "What were Clorox's net earnings in fiscal year 2023, in millions of dollars?", "161", 28, "Net earnings", 1)
q(c, "balance", False, "What were Clorox's total assets at the end of fiscal year 2024, in millions of dollars?", "5,751", 30, "Total assets", 0)
q(c, "balance", False, "What were Clorox's net inventories at the end of fiscal year 2023, in millions of dollars?", "696", 30, "Inventories, net", 1)
q(c, "computation", False, "By what percentage did Clorox's net sales change from fiscal year 2023 to fiscal year 2024, rounded to one decimal?",
  growth(7093, 7389), 28, check=rows(c, 28, "Net sales", 0, 1))
q(c, "control", False, "What were Clorox's cash and cash equivalents as of June 30, 2024, in millions of dollars?", "202", 30, "Cash and cash equivalents", 0)
# Five Below: fiscal 2024 = the year ended February 1, 2025; income statement labelled 2024 2023 2022, balance sheet dated.
f = "fivebelow_fy2024_ar"
q(f, "income", False, "What were Five Below's net sales in fiscal 2024, in thousands of dollars?", "3,876,527", 54, "Net sales", 0)
q(f, "income", False, "What was Five Below's net income in fiscal 2023, in thousands of dollars?", "301,106", 54, "Net income", 1)
q(f, "balance", True, "What were Five Below's total assets at the end of fiscal 2024, in thousands of dollars?", "4,339,574", 53, None, None,
  check=[{"page": 53, "row": "Total assets", "value": "4,339,574", "column": 0, "visual": "balance sheet total row, column February 1, 2025"}])
q(f, "balance", True, "What were Five Below's inventories at the end of fiscal 2023, in thousands of dollars?", "584,627", 53, "Inventories", 1)
q(f, "computation", False, "By what percentage did Five Below's net sales grow from fiscal 2023 to fiscal 2024, rounded to one decimal?",
  growth(3876527, 3559369), 54, check=rows(f, 54, "Net sales", 0, 1))
q(f, "control", False, "What were Five Below's cash and cash equivalents as of February 1, 2025, in thousands of dollars?", "331,718", 53, "Cash and cash equivalents", 0)
# Gap: fiscal 2024 = the year ended February 1, 2025; income statement labelled by fiscal year, balance sheet by end-date year.
g = "gap_fy2024_ars"
q(g, "income", False, "What were Gap Inc.'s net sales in fiscal 2024, in millions of dollars?", "15,086", 50, "Net sales", 0)
q(g, "income", False, "What was Gap Inc.'s net income in fiscal 2023, in millions of dollars?", "502", 50, "Net income (loss)", 1)
q(g, "balance", True, "What were Gap Inc.'s total assets at the end of fiscal 2024, in millions of dollars?", "11,885", 49, "Total assets", 0)
q(g, "balance", True, "What were Gap Inc.'s cash and cash equivalents at the end of fiscal 2023, in millions of dollars?", "1,873", 49, "Cash and cash equivalents", 1)
q(g, "computation", True, "What was Gap Inc.'s current ratio (total current assets divided by total current liabilities) at the end of fiscal 2024, rounded to two decimals?",
  r(D(5203) / D(3256), 2), 49, check=[{"page": 49, "row": "Total current assets", "column": 0}, {"page": 49, "row": "Total current liabilities", "column": 0}])
q(g, "control", False, "What were Gap Inc.'s total current assets as of February 1, 2025, in millions of dollars?", "5,203", 49, "Total current assets", 0)
# Kohl's: fiscal 2024 = the year ended February 1, 2025; balance sheet dated.
k = "kohls_fy2024_10k"
q(k, "income", False, "What were Kohl's net sales in fiscal 2024, in millions of dollars?", "15,385", 41, "Net sales", 0)
q(k, "income", False, "What was Kohl's net income in fiscal 2023, in millions of dollars?", "317", 41, "Net income (loss)", 1)
q(k, "balance", True, "What were Kohl's total assets at the end of fiscal 2024, in millions of dollars?", "13,559", 40, "Total assets", 0)
q(k, "balance", True, "What were Kohl's merchandise inventories at the end of fiscal 2023, in millions of dollars?", "2,880", 40, "Merchandise inventories", 1)
q(k, "computation", False, "By what percentage did Kohl's net sales change from fiscal 2023 to fiscal 2024, rounded to one decimal?",
  growth(15385, 16586), 41, check=rows(k, 41, "Net sales", 0, 1))
q(k, "control", False, "What were Kohl's cash and cash equivalents as of February 1, 2025, in millions of dollars?", "134", 40, "Cash and cash equivalents", 0)
# Macy's: references to "2024" are to the fiscal year ended February 1, 2025; balance sheet headed 2025 2024.
m = "macys_fy2024_10k"
q(m, "income", False, "What were Macy's net sales in fiscal 2024, in millions of dollars?", "22,293", 40, "Net sales", 0)
q(m, "income", False, "What was Macy's net income in fiscal 2023, in millions of dollars?", "45", 40, "Net income", 1)
q(m, "balance", True, "What were Macy's total assets at the end of fiscal 2024, in millions of dollars?", "16,402", 42, "Total Assets", 0)
q(m, "balance", True, "What were Macy's merchandise inventories at the end of fiscal 2023, in millions of dollars?", "4,361", 42, "Merchandise inventories", 1)
q(m, "computation", True, "By how much did Macy's total assets change from the end of fiscal 2023 to the end of fiscal 2024, in millions of dollars?",
  str(16402 - 16246), 42, check=rows(m, 42, "Total Assets", 0, 1))
q(m, "control", False, "What were Macy's cash and cash equivalents as of February 1, 2025, in millions of dollars?", "1,306", 42, "Cash and cash equivalents", 0)
# Mattel: calendar year.
t = "mattel_2023_10k"
q(t, "income", False, "What were Mattel's net sales in 2023, in thousands of dollars?", "5,441,219", 53, "Net Sales", 0)
q(t, "income", False, "What was Mattel's net income in 2022, in thousands of dollars?", "393,913", 53, "Net Income", 1)
q(t, "balance", False, "What were Mattel's total assets at the end of 2023, in thousands of dollars?", "6,435,822", 52, "Total Assets", 0)
q(t, "balance", False, "What were Mattel's inventories at the end of 2022, in thousands of dollars?", "894,064", 52, "Inventories", 1)
q(t, "computation", False, "By what percentage did Mattel's net income change from 2022 to 2023, rounded to one decimal?",
  growth(214352, 393913), 53, check=rows(t, 53, "Net Income", 0, 1))
q(t, "control", False, "What were Mattel's total current assets as of December 31, 2023, in thousands of dollars?", "3,122,347", 52, "Total current assets", 0)
# Signet: names fiscal years by their end year (Fiscal 2025 ended February 1, 2025): headers 2025 2024 match.
s = "signet_fy2025_ar"
q(s, "income", False, "What were Signet Jewelers' sales in Fiscal 2025, in millions of dollars?", "6,703.8", 51, "Sales", 0)
q(s, "income", False, "What were Signet Jewelers' sales in Fiscal 2024, in millions of dollars?", "7,171.1", 51, "Sales", 2)
q(s, "balance", False, "What were Signet Jewelers' total assets at the end of Fiscal 2025, in millions of dollars?", "5,726.6", 73, "Total assets", 0)
q(s, "balance", False, "What were Signet Jewelers' cash and cash equivalents at the end of Fiscal 2024, in millions of dollars?", "1,378.7", 73, "Cash and cash equivalents", 1)
q(s, "computation", False, "By what percentage did Signet Jewelers' sales change from Fiscal 2024 to Fiscal 2025, rounded to one decimal?",
  growth(D("6703.8"), D("7171.1")), 51, check=rows(s, 51, "Sales", 0, 2))
q(s, "control", False, "What were Signet Jewelers' total current assets as of February 1, 2025, in millions of dollars?", "2,712.2", 73, "Total current assets", 0)
# Starbucks: fiscal 2024 ended September 29, 2024.
sb = "starbucks_fy2024_ar"
q(sb, "income", False, "What were Starbucks' total net revenues in fiscal 2024, in millions of dollars?", "36,176.2", 53, "Total net revenues", 0)
q(sb, "income", False, "What were net earnings attributable to Starbucks in fiscal 2023, in millions of dollars?", "4,124.5", 53, "Net earnings attributable to Starbucks", 1)
q(sb, "balance", False, "What were Starbucks' total assets at the end of fiscal 2024, in millions of dollars?", "31,339.3", 55, "TOTAL ASSETS", 0)
q(sb, "balance", False, "What were Starbucks' inventories at the end of fiscal 2023, in millions of dollars?", "1,806.4", 55, "Inventories", 1)
q(sb, "computation", False, "By what percentage did Starbucks' total net revenues grow from fiscal 2023 to fiscal 2024, rounded to one decimal?",
  growth(D("36176.2"), D("35975.6")), 53, check=rows(sb, 53, "Total net revenues", 0, 1))
q(sb, "control", False, "What were Starbucks' cash and cash equivalents as of September 29, 2024, in millions of dollars?", "3,286.2", 55, "Cash and cash equivalents", 0)
# Torrid: "fiscal year 2024" = the year ended February 1, 2025; statements dated (headers 2025 2024 2023).
td = "torrid_fy2024_ar"
q(td, "income", True, "What were Torrid's net sales in fiscal year 2024, in thousands of dollars?", "1,103,737", 62, "Net sales", 0)
q(td, "income", True, "What was Torrid's net income in fiscal year 2023, in thousands of dollars?", "11,619", 62, "Net income", 1)
q(td, "balance", True, "What were Torrid's total assets at the end of fiscal year 2024, in thousands of dollars?", "488,441", 61, "Total assets", 0)
q(td, "balance", True, "What was Torrid's inventory at the end of fiscal year 2023, in thousands of dollars?", "142,199", 61, "Inventory", 1)
q(td, "computation", True, "By what percentage did Torrid's net sales change from fiscal year 2023 to fiscal year 2024, rounded to one decimal?",
  growth(1103737, 1151945), 62, check=rows(td, 62, "Net sales", 0, 1))
q(td, "control", False, "What were Torrid's net sales for the fiscal year ended February 1, 2025, in thousands of dollars?", "1,103,737", 62, "Net sales", 0)
# Tractor Supply: fiscal 2024 ended December 28, 2024.
ts = "tractorsupply_2024_ar"
q(ts, "income", False, "What were Tractor Supply's net sales in fiscal 2024, in thousands of dollars?", "14,883,231", 58, "Net sales", 0)
q(ts, "income", False, "What was Tractor Supply's net income in fiscal 2023, in thousands of dollars?", "1,107,226", 58, "Net income", 1)
q(ts, "balance", False, "What were Tractor Supply's total assets at the end of fiscal 2024, in thousands of dollars?", "9,805,485", 60, "Total assets", 0)
q(ts, "balance", False, "What were Tractor Supply's inventories at the end of fiscal 2023, in thousands of dollars?", "2,645,854", 60, "Inventories", 1)
q(ts, "computation", False, "By what percentage did Tractor Supply's net sales grow from fiscal 2023 to fiscal 2024, rounded to one decimal?",
  growth(14883231, 14555741), 58, check=rows(ts, 58, "Net sales", 0, 1))
q(ts, "control", False, "What were Tractor Supply's cash and cash equivalents as of December 28, 2024, in thousands of dollars?", "251,491", 60, "Cash and cash equivalents", 0)

# Verification: each gold (or operand) is the column-th number of its row on its page.
NUM = re.compile(r"\(?\d[\d,]*(?:\.\d+)?\)?")
cache = {}
def page_lines(doc, page):
    if (doc, page) not in cache:
        pdf = pymupdf.open(f"{REPO}/data/external/fiscal_dev/pdfs/{doc}.pdf")
        text = page_text(get_page(pdf, page), ocr_min_native_words=10**9 if doc.startswith("fivebelow") else 30).text
        cache[doc, page] = [" ".join(l.split()) for l in text.splitlines() if l.strip()]
    return cache[doc, page]
bad = []
for x in Q:
    for v in x["verify"]:
        line = next((l for l in page_lines(x["doc"], v["page"]) if l.lower().startswith(v["row"].lower())
                     and len(NUM.findall(l[len(v["row"]):])) >= 2), None)
        if line is None:
            bad.append((x["id"], "row not found", v["row"])); continue
        nums = [n for n in NUM.findall(line[len(v["row"]):]) if n.strip("()")]
        v["printed_row"] = line[:140]
        v["printed"] = nums[v["column"]] if v["column"] < len(nums) else None
        if "value" in v and v["printed"] != v["value"]:
            bad.append((x["id"], v["printed"], v["value"], line[:100]))
print("questions", len(Q), "at risk", sum(x["at_risk"] for x in Q), "| verification problems:", bad)
json.dump(Q, open(sys.argv[1], "w"), indent=1)
