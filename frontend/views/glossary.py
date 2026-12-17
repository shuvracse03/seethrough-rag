"""Glossary screen: short definitions of the terms used on the other screens."""

import streamlit as st

# Section title -> (term, definition). Names match the ones shown in the controls.
SECTIONS = {
    "Basics": [
        ("Collection", "A named set of documents that are searched together."),
        ("Chunk", "A small piece of a document. Search finds chunks, not whole documents."),
        ("Token", "The unit a model reads text in, roughly three quarters of an English word."),
        ("Embedding", "A list of numbers standing for a text's meaning. Similar texts are close."),
        ("Index build", "One way of cutting a collection into chunks and storing them for search."),
        ("Pipeline", "A saved set of search, reranking, context and answer settings."),
        ("RAG", "Retrieval-augmented generation: find relevant text, then answer from it."),
    ],
    "Chunking strategies": [
        ("fixed", "Cuts the text into windows of equal size, with some overlap."),
        ("recursive", "Splits at paragraphs, then lines, sentences and words. The default."),
        ("sentence", "Groups a set number of whole sentences."),
        ("layout", "Follows the document's structure: sections, tables, slides and sheets."),
        ("parent_child", "Searches small child chunks and can show the larger parent."),
        ("semantic", "Splits where the topic changes, judged by embeddings."),
        ("contextual_header", "Another strategy, with the title and headings added to each chunk."),
        ("proposition", "A language model rewrites the text as single facts. Slow."),
    ],
    "Query changes (before search)": [
        ("Rewrite", "Searches with a clearer version of your question."),
        ("Multi-query", "Also searches other phrasings and merges the results."),
        ("HyDE", "Writes a made-up answer and searches for text that resembles it."),
    ],
    "Retrieval strategies": [
        ("dense", "Finds chunks with a similar meaning, using embeddings."),
        ("bm25", "Finds chunks sharing words with the question. Good for names and codes."),
        ("hybrid", "Runs dense and bm25 and merges the two rankings."),
        ("mmr", "Picks chunks that are relevant but not repeats of each other."),
        ("RRF", "Reciprocal Rank Fusion: merges rankings by each result's position."),
        ("top_k", "How many chunks are kept."),
        ("candidate_k", "How many chunks are collected before reranking or MMR chooses."),
    ],
    "Reranking and context": [
        ("Reranking", "A second model re-orders the retrieved chunks and the best are kept."),
        ("Cross-encoder", "The reranking model. It reads the question and a chunk together."),
        ("Parent chunk", "Gives the model the larger passage around a child chunk."),
        ("Neighbouring chunks", "Adds the chunks just before and after a found chunk."),
        ("Compression", "Keeps only the sentences closest to the question."),
        ("Context limit", "The most tokens of source text the model is given."),
        ("Citation", "A number in the answer pointing to the chunk it came from."),
    ],
    "Retrieval metrics (1 is best)": [
        ("k", "How many top results are scored."),
        ("Relevant", "A chunk holding an expected passage, or from an expected document."),
        ("Precision@k", "Share of the top k results that are relevant."),
        ("Recall@k", "Share of the relevant items found in the top k."),
        ("Hit rate@k", "1 if anything relevant is in the top k, otherwise 0."),
        ("MRR@k", "Mean reciprocal rank: 1 divided by the position of the first relevant result."),
        ("MAP@k", "Mean average precision: rewards ranking all relevant results early."),
        ("NDCG@k", "Compares the ranking with the ideal one. Lower positions count for less."),
    ],
    "Answer metrics": [
        ("Correct", "The judge's score for agreement with the reference answer."),
        ("Faithful", "The judge's score for how well the sources support the answer."),
        ("Answer relevance", "The judge's score for whether the reply addresses the question."),
        ("Completeness", "The judge's score for whether nothing important is missing."),
        ("Citations right", "Share of cited chunks that are relevant."),
        ("Citation coverage", "Share of the answer's sentences that carry a citation."),
        ("Context recall", "Share of expected passages in the text the model was given."),
        ("Answered or declined rightly", "Answered when it could, said it did not know when not."),
        ("Judge", "A language model that grades answers. Its scores are estimates."),
        ("Baseline", "The first pipeline of an experiment, which the others are compared with."),
    ],
}


def show() -> None:
    st.subheader("Glossary")
    for title, terms in SECTIONS.items():
        st.markdown(f"#### {title}")
        st.markdown("\n".join(f"- **{term}**: {meaning}" for term, meaning in terms))
