import pytest
from fakes import HTML, FakeModels

from clef_rag.ingest import ingest


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    for name in ("paper1", "paper2", "preface"):
        (data / f"{name}.pdf").write_bytes(b"%PDF-1.7\n" + name.encode())
    html = tmp_path / "catalog.html"
    html.write_text(HTML)

    def extraction(path):
        text = (
            "Alpha uses sparse retrieval and reranking. "
            if path.stem == "paper1"
            else "Beta uses classification of biomedical entities. "
        )
        return {
            "pages": [
                {"page": 1, "text": text * 90},
                {"page": 2, "text": "Conclusion. " * 60},
            ],
            "warnings": [],
            "error": "",
        }

    monkeypatch.setattr("clef_rag.ingest.extract_pdf", extraction)
    models = FakeModels()
    directory = tmp_path / "index"
    manifest = ingest(data, directory, models, html_file=html, progress=lambda _: None)
    return data, directory, html, models, manifest
