"""Build the report PDF from report/report.md.

Tables are not typed by hand: a line `{{table:<name>}}` in report.md is replaced by a table generated from
artifacts/results/<name>.csv by the function of the same name below, so every number in the PDF comes from a file the
notebook wrote. Figures are referenced as ../artifacts/figures/<name>.png.

Usage (from the repository root):
    .venv/bin/python report/build_report.py
Needs Google Chrome (headless print to PDF).
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import markdown
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "artifacts" / "results"
OUT_HTML = HERE / "report.html"
OUT_PDF = HERE / "2025paml539_ANLP_A1_Report.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def csv(name, **kw):
    return pd.read_csv(RES / f"{name}.csv", **kw)


def md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


# ---- one function per table ------------------------------------------------------------------------------
def tokenizers():
    d = csv("b_tokenizer_comparison")
    d = d[["tokenizer", "full vocabulary", "distinct tokens used on train", "avg tokens / tweet", "max",
           "test tokens unknown (%)", "test tweets with an unknown (%)"]]
    d.columns = ["Tokenizer", "Vocabulary", "Distinct used (train)", "Tokens/tweet", "Max", "Unknown test tokens %",
                 "Test tweets with unknown %"]
    d["Tokenizer"] = d["Tokenizer"].str.replace(r" \(.*\)", "", regex=True)
    return md(d)


def rare_words():
    d = csv("b_rare_words")[["word", "preprocess() output", "seen in train (raw form)?", "WordPiece", "Byte-level BPE"]]
    d.columns = ["Word", "After preprocess()", "Word-level: train count", "WordPiece (BERT)", "Byte-level BPE (GPT-2)"]
    d["Word-level: train count"] = d["Word-level: train count"].str.split(": ").str[-1]
    for c in d.columns:
        d[c] = d[c].map(lambda v: f"`{v}`" if c != "Word-level: train count" else v)
    return md(d)


def vocab_stages():
    d = csv("b_vocab_by_stage")
    d.columns = ["Variant (train set)", "Vocabulary", "Tokens/tweet", "Words seen once"]
    return md(d)


def results():
    d = csv("c_results")
    d = d[["representation", "dimensions", "accuracy", "macro-F1", "F1 negative", "F1 neutral", "F1 positive",
           "recall negative", "build features (s)"]]
    d.columns = ["Representation", "Dims", "Accuracy", "Macro-F1", "F1 neg", "F1 neu", "F1 pos", "Recall neg",
                 "Build (s)"]
    d = d.astype(object).fillna("")
    for c in ["Accuracy", "Macro-F1"]:
        d[c] = d[c].map(lambda v: f"{v:.3f}" if v != "" else v)
    best = d.iloc[:4]["Macro-F1"].astype(float).idxmax()
    d.loc[best, "Macro-F1"] = f"**{d.loc[best, 'Macro-F1']}**"
    d["Dims"] = d["Dims"].map(lambda v: f"{int(v):,}" if v != "" and v != 0 else "–")
    return md(d)


def ablation():
    d = csv("c_ablation_stopwords")
    d.columns = ["Variant", "Features", "Tokens/tweet", "Accuracy", "Macro-F1", "Macro-F1, negation tweets (n=986)",
                 "F1 neutral"]
    d["Variant"] = d["Variant"].str[2:]
    return md(d)


def three_cases():
    d = csv("c_three_cases")[["tweet", "true", "R1", "R2", "R3", "R4", "unseen by R1/R2"]]
    d.columns = ["Test tweet", "True", "R1", "R2", "R3", "R4", "Unseen by R1/R2"]
    return md(d)


def search():
    d = csv("d_search_results")
    rows = []
    for q in d["query"].unique():
        for rep in ["R2 TF-IDF", "R4 MiniLM"]:
            s = d[(d["query"] == q) & (d["representation"] == rep)].head(3)
            for _, r in s.iterrows():
                txt = re.sub(r"@\w+\s*", "", r["text"]).strip()
                txt = re.sub(r"https?://\S+", "", txt).strip()
                rows.append({"Query": q if (rep == "R2 TF-IDF" and r["rank"] == 1) else "",
                             "Rep.": rep.split()[0] if r["rank"] == 1 else "", "#": r["rank"],
                             "cos": f"{r['cosine']:.2f}", "Retrieved training tweet": txt[:105] + ("…" if len(txt) > 105 else ""),
                             "Label": r["airline_sentiment"][:3]})
    return md(pd.DataFrame(rows))


def agreement():
    d = csv("d_label_agreement")
    d = d[d["representation"] != "queries"]
    d.columns = ["Representation", "Label agreement@5", "ms/query (ranking)"]
    d = d.astype(object).fillna("")
    return md(d)


def glove():
    n = csv("d_glove_neighbours", index_col=0)
    a = csv("d_glove_analogies")
    p = csv("d_glove_polysemy", index_col=0).head(5)
    left = n.reset_index(drop=True)
    left.insert(0, "#", range(1, len(left) + 1))
    right = p.reset_index(drop=True)
    table1 = md(pd.concat([left, right.add_prefix("")], axis=1))
    return table1 + "\n\n" + md(a.rename(columns={"analogy": "Analogy (b − a + c)", "top-3 answers": "Top-3 GloVe answers"}))


def sims():
    w = csv("d_antonym_word_sims")
    s = csv("d_sentence_pair_sims")
    w_txt = ", ".join(f"*{r['word pair']}* {r['GloVe cosine']:.2f}" for _, r in w.iterrows())
    return f"GloVe cosine of antonyms: {w_txt}.\n\n" + md(s.rename(columns={"sentence pair": "Sentence pair (cosine)"}))


TABLES = {f.__name__: f for f in [tokenizers, rare_words, vocab_stages, results, ablation, three_cases, search,
                                  agreement, glove, sims]}

CSS = """
@page { size: A4; margin: 13mm 13mm 12mm 13mm; }
body { font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; font-size: 8.7pt; line-height: 1.32; color: #111; }
h1 { font-size: 14pt; margin: 0 0 2px 0; }
h2 { font-size: 10.5pt; margin: 9px 0 3px 0; border-bottom: 1px solid #999; padding-bottom: 1px; }
h3 { font-size: 9pt; margin: 6px 0 2px 0; }
p { margin: 2px 0 4px 0; }
ul, ol { margin: 2px 0 4px 0; padding-left: 16px; }
li { margin: 0 0 1px 0; }
table { border-collapse: collapse; margin: 3px 0 6px 0; font-size: 7.6pt; width: 100%; }
th, td { border: 1px solid #bbb; padding: 1.5px 4px; text-align: left; vertical-align: top; }
th { background: #eef1f5; }
code { font-family: Menlo, monospace; font-size: 7.3pt; background: #f4f4f4; padding: 0 1px; }
img { max-width: 100%; }
.sub { color: #444; font-size: 8.3pt; margin-bottom: 6px; }
.fig { text-align: center; margin: 3px 0; }
.caption { font-size: 7.6pt; color: #444; text-align: center; margin-top: 0; }
.pb { page-break-before: always; }
"""


def main():
    src = (HERE / "report.md").read_text(encoding="utf-8")
    src = re.sub(r"\{\{table:(\w+)\}\}", lambda m: TABLES[m.group(1)](), src)
    head = json.loads((RES / "versions.json").read_text())
    src = src.replace("{{python}}", head["python"])
    body = markdown.markdown(src, extensions=["tables", "md_in_html"])
    html = f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
    OUT_HTML.write_text(html, encoding="utf-8")
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={OUT_PDF}", OUT_HTML.as_uri()], check=True, capture_output=True)
    print("wrote", OUT_PDF)


if __name__ == "__main__":
    main()
