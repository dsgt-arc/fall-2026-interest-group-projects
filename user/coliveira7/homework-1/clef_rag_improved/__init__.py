"""Drop-in improved retriever for the shared clef_rag package (see retrieve.py)."""

from clef_rag_improved.retrieve import ImprovedRetriever, llm_scorer

__all__ = ["ImprovedRetriever", "install", "llm_scorer"]


def install(*, rerank=True, rerank_n=10):
    """Make clef_rag's ask, evaluate and search commands use ImprovedRetriever.

    The shared package refers to `Retriever` by module-level name in these three
    modules, so rebinding them swaps the retriever without editing starter code.
    """
    import clef_rag.answer
    import clef_rag.cli
    import clef_rag.evaluate

    def factory(index, models):
        return ImprovedRetriever(index, models, rerank=rerank, rerank_n=rerank_n)

    for module in (clef_rag.answer, clef_rag.cli, clef_rag.evaluate):
        module.Retriever = factory
