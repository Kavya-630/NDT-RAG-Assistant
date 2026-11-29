import html

import gradio as gr  # type: ignore[import-not-found]

from rag import pipeline

EXAMPLES = [
    "What is ultrasonic testing and how does it detect flaws?",
    "What are the main steps of liquid penetrant testing?",
    "What is the principle behind magnetic particle inspection?",
    "Who won the FIFA World Cup in 2022?",  # should be declined
]

CSS = """
.badge{display:inline-block;padding:4px 12px;border-radius:999px;font-weight:600;font-size:14px;color:#fff}
.ok{background:#15803d}.warn{background:#b45309}.nf{background:#475569}
.src{border:1px solid #cbd5e1;border-radius:8px;padding:10px;margin:8px 0}
.src.cited{border-color:#2563eb;background:rgba(37,99,235,.06)}
.src small{opacity:.75}

/* Right-side Sources scrollbar */
#sources-container {
    height: 420px;
    overflow-y: auto;
    overflow-x: hidden;
    padding: 8px;
}
"""


def badge_html(res):
    if res["status"] == "not_found":
        return '<span class="badge nf">Not found in the documents</span>'
    cls = "ok" if res["label"] == "Supported" else "warn"
    out = f'<span class="badge {cls}">{html.escape(res["label"])}</span> &nbsp; Confidence: <b>{html.escape(res["confidence"])}</b>'
    d = res["details"]
    notes = []
    if d["llm"]["unsupported"] and not d["llm"]["ok"]:
        notes += [f"LLM check: {html.escape(c)}" for c in d["llm"]["unsupported"]]
    notes += [f"Low similarity: {html.escape(s)}" for s in d["sim"]["weak"]]
    if notes:
        out += "<ul>" + "".join(f"<li>{n}</li>" for n in notes) + "</ul>"
    return out

def respond(message, history, hybrid):
    history = history or []
    if not message or not message.strip():
        return history, "", "", ""
    try:
        res = pipeline.ask(message.strip(), hybrid=hybrid)
    except Exception as e:  # missing token, no PDFs, API error...
        history += [{"role": "user", "content": message}, {"role": "assistant", "content": f"Error: {e}"}]
        return history, "", "", ""
    history += [{"role": "user", "content": message}, {"role": "assistant", "content": res["answer"]}]
    return history, "", badge_html(res), sources_html(res)

def upload(files):
    if not files:
        return "No files selected."
    try:
        pipeline.add_pdfs([f if isinstance(f, str) else f.name for f in files])
        return f"Indexed {len(files)} file(s). Ready."
    except Exception as e:
        return f"Upload failed: {e}"


with gr.Blocks(title="NDT Document Q&A", css=CSS) as demo:
    gr.Markdown("# NDT Document Q&A\nAnswers come only from the indexed documents, with file and page citations.")
    with gr.Row():
        with gr.Column(scale=3):
            chat = gr.Chatbot(type="messages", height=420, label="Chat")
            box = gr.Textbox(placeholder="Ask a question about the NDT documents...", show_label=False)
            with gr.Row():
                send = gr.Button("Ask", variant="primary")
                clear = gr.Button("Clear")
            gr.Examples(EXAMPLES, inputs=box, label="Try these")
            badge = gr.HTML(label="Verification")
        
        with gr.Column(scale=2):

            # Hybrid search option
            hybrid = gr.Checkbox(
                value=True,
                label="Hybrid search (semantic + keyword)"
            )

            # Upload PDFs section
            with gr.Accordion("Upload your own PDFs", open=True):
                files = gr.File(
                    file_types=[".pdf"],
                    file_count="multiple",
                    label="Select PDF documents"
                )
                status = gr.Markdown()
                files.upload(upload, files, status)

            # Sources section (below upload)
            gr.Markdown("### Sources")
            sources = gr.HTML(elem_id="sources-container")


    outs = [chat, box, badge, sources]
    box.submit(respond, [box, chat, hybrid], outs)
    send.click(respond, [box, chat, hybrid], outs)
    clear.click(lambda: ([], "", "", ""), None, outs)


def sources_html(res):
    if not res["sources"]:
        return ""
    groups = {}
    for h in res["sources"]:
        g = groups.setdefault((h["file"], h["page"]), {"ranks": [], "texts": [], "score": 0.0})
        g["ranks"].append(h["rank"])
        g["texts"].append(h["text"])
        g["score"] = max(g["score"], h["score"])

    def sort_key(item):
        ranks = item[1]["ranks"]
        return (not any(r in res["cited"] for r in ranks), min(ranks))

    parts = []
    for (file, page), g in sorted(groups.items(), key=sort_key):
        cited = any(r in res["cited"] for r in g["ranks"])
        labels = "".join(f"[{r}]" for r in g["ranks"])
        excerpt = " ... ".join(t[:300] for t in g["texts"])
        parts.append(
            f'<div class="src {"cited" if cited else ""}"><b>{labels} {html.escape(file)}</b>'
            f' &middot; page {page} &middot; <small>best score {g["score"]:.2f}'
            f'{" &middot; cited in answer" if cited else ""}</small>'
            f'<br><small>{html.escape(excerpt)}</small></div>'
        )
    return "".join(parts)

if __name__ == "__main__":
    demo.launch()
