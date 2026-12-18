from agentic.common.retrieval import BM25Retriever, chunk_document
from agentic.common.text import truncate_words


def test_chunks_keep_their_heading():
    chunks = chunk_document("# Refunds\n\nMonthly refunds within 14 days.\n\n# Invoices\n\nPDF.",
                            "policy.md")
    assert [(c.id, c.title) for c in chunks] == [("policy#1", "Refunds"), ("policy#2", "Invoices")]


def test_bm25_ranks_relevant_chunk_first():
    chunks = chunk_document("# A\n\nThe desktop app does not sync files.\n\n# B\n\n"
                            "Invoices can be downloaded as PDF.", "kb.md")
    hits = BM25Retriever(chunks).search("my invoices download", k=2)
    assert hits[0].chunk.title == "B" and "invoic" in hits[0].matched


def test_pdf_knowledge_base_is_supported(tmp_path):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    pdf = tmp_path / "sla.pdf"
    c = canvas.Canvas(str(pdf), pagesize=A4)
    c.drawString(72, 800, "Enterprise customers receive a 99.95% uptime commitment.")
    c.save()
    hits = BM25Retriever.from_paths([pdf]).search("uptime commitment")
    assert hits and "99.95%" in hits[0].chunk.text


def test_truncate_words_prefers_sentence_boundary():
    text = "One two three four. Five six seven eight nine ten."
    assert truncate_words(text, 7) == "One two three four."
    assert truncate_words("a b c", 10) == "a b c"
