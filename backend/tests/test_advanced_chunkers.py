"""Layout, parent-child, semantic, contextual-header and proposition chunking."""

import itertools
import random
import re

import pytest

from app.core.exceptions import InvalidConfigError
from app.ingestion import tokenizer
from app.ingestion.chunkers import registry
from app.ingestion.chunkers.base import MAX_EMBED_TOKENS, ChunkContext, SourceText
from app.ingestion.models import Block, ParsedDocument
from app.ingestion.parsers.docling_parser import compact_table

WORDS = "leave policy employee unbelievably e-mail 3.14 naïve 休暇 the a of. and? stop!".split()


def document(*blocks, page_is_unit=False):
    return ParsedDocument(
        parser_name="t", parser_version="1", blocks=list(blocks), page_is_unit=page_is_unit
    )


def para(text, headings=(), page=None):
    return Block(type="paragraph", text=text, headings=list(headings), page=page)


def head(text, headings, page=None):
    return Block(type="heading", text=text, headings=list(headings), page=page)


def table(rows, headings=(), page=None):
    lines = ["| grade | days |", "|-------|------|", *(f"| g{i} | {i} |" for i in range(rows))]
    return Block(type="table", text="\n".join(lines), headings=list(headings), page=page)


def random_document(seed):
    rng = random.Random(seed)
    blocks, path, page = [], [], 1
    for number in range(rng.randint(1, 25)):
        kind = rng.choice(["heading", "paragraph", "paragraph", "paragraph", "table"])
        page += rng.random() < 0.2
        if kind == "heading":
            path = [*path[: rng.randint(0, 2)], f"Heading {number}"]
            blocks.append(head(path[-1], path, page))
        elif kind == "table":
            blocks.append(table(rng.choice([1, 8, 300]), path, page))
        else:
            words = rng.choices(WORDS, k=rng.choice([1, 5, 40, 500]))
            blocks.append(para(rng.choice([" ", ". ", "\n"]).join(words), path, page))
    if seed % 4 == 0:
        blocks.append(para("-" * 3000, path, page))
    return document(*blocks, page_is_unit=seed % 3 == 0)


class Embedder:
    """Two topics: texts mentioning 'cat' point one way, everything else the other."""

    def embed_documents(self, texts):
        return [[1.0, 0.0] if "cat" in text.lower() else [0.0, 1.0] for text in texts]


class Chat:
    def __init__(self, reply=None):
        self.reply = reply or (lambda user: re.split(r"(?<=\.)\s+", user))

    def revision(self, model):
        return "r1"

    def generate_json(self, model, system, user, schema):
        return {"propositions": self.reply(user)}


def run(parsed, name, parameters=None, llm=None, filename="handbook.pdf"):
    _, config = registry.resolve(name, parameters)
    context = ChunkContext(filename=filename, embedder=Embedder(), llm=llm or Chat())
    return registry.chunk_document(parsed, name, config, context), config


CONFIGS = [
    ("layout", {}),
    ("layout", {"max_chunk_size": 16}),
    ("layout", {"max_chunk_size": 80, "chunk_overlap": 20, "keep_tables_whole": False}),
    ("layout", {"respect_headings": False, "merge_small_blocks": False}),
    ("layout", {"repeat_table_header": False, "keep_tables_whole": False, "max_chunk_size": 40}),
    ("parent_child", {}),
    ("parent_child", {"child_size": 16, "child_overlap": 0, "parent_size": 32}),
    ("parent_child", {"parent_scope": "document", "child_size": 60, "child_overlap": 40}),
    ("semantic", {}),
    ("semantic", {"max_chunk_size": 40, "min_chunk_size": 10, "chunk_overlap": 12}),
    ("semantic", {"buffer_size": 0, "breakpoint_percentile": 50, "min_chunk_size": 0}),
    ("contextual_header", {}),
    ("contextual_header", {"base_strategy": "layout", "base_parameters": {"max_chunk_size": 50}}),
    ("contextual_header", {"base_strategy": "semantic"}),
]


@pytest.mark.parametrize(("name", "parameters"), CONFIGS)
@pytest.mark.parametrize("seed", range(10))
def test_invariants(name, parameters, seed):
    parsed = random_document(seed)
    chunks, _ = run(parsed, name, parameters)
    text = SourceText(parsed).text

    covered = bytearray(len(text))
    for position, chunk in enumerate(chunks):
        assert chunk.content.strip() == chunk.content != ""
        if not chunk.extra.get("derived"):
            assert chunk.content == text[chunk.start_char : chunk.end_char]
        if chunk.role != "parent":
            assert chunk.token_count <= MAX_EMBED_TOKENS
            assert tokenizer.count_tokens(chunk.embed_text) <= 2040
            covered[chunk.start_char : chunk.end_char] = b"\1" * (chunk.end_char - chunk.start_char)
        if chunk.role == "child":
            parent = chunks[chunk.parent]
            assert chunk.parent < position and parent.role == "parent"
            assert parent.start_char <= chunk.start_char and chunk.end_char <= parent.end_char
    missing = [i for i in range(len(text)) if not covered[i] and not text[i].isspace()]
    # A repeated table header replaces the Markdown rule line between header and rows.
    assert all(text[i] in "|-" for i in missing), "text was lost"
    assert chunks == run(parsed, name, parameters)[0]


def test_layout_follows_sections_and_keeps_headings_with_text():
    parsed = document(
        head("Handbook", ["Handbook"], 1),
        head("Leave", ["Handbook", "Leave"], 1),
        para("Twenty days.", ["Handbook", "Leave"], 1),
        para("Carry over five.", ["Handbook", "Leave"], 2),
        head("Security", ["Handbook", "Security"], 2),
        para("Wear a badge.", ["Handbook", "Security"], 2),
    )
    chunks, _ = run(parsed, "layout")
    assert [c.content for c in chunks] == [
        "Handbook\n\nLeave\n\nTwenty days.\n\nCarry over five.",
        "Security\n\nWear a badge.",
    ]
    assert [c.pages for c in chunks] == [[1, 2], [2]]
    merged, _ = run(parsed, "layout", {"respect_headings": False})
    assert len(merged) == 1
    single, _ = run(parsed, "layout", {"merge_small_blocks": False})
    assert [c.content for c in single] == [
        "Handbook\n\nLeave\n\nTwenty days.",
        "Carry over five.",
        "Security\n\nWear a badge.",
    ]


def test_layout_never_merges_slides():
    slides = document(para("one", page=1), para("two", page=2), page_is_unit=True)
    assert [c.content for c in run(slides, "layout")[0]] == ["one", "two"]


def test_layout_tables():
    parsed = document(para("Intro."), table(100))
    whole, _ = run(parsed, "layout", {"max_chunk_size": 100})
    assert [c.block_types for c in whole] == [["paragraph"], ["table"]]
    assert whole[1].token_count > 100  # kept whole above the chunk size

    split, _ = run(parsed, "layout", {"max_chunk_size": 100, "keep_tables_whole": False})
    pieces = [c for c in split if c.block_types == ["table"]]
    assert len(pieces) > 3
    assert all(c.content.startswith("| grade | days |\n|-------|------|\n| g") for c in pieces)
    assert all(c.token_count <= 100 for c in pieces)
    rows = [line for c in pieces for line in c.content.splitlines()[2:]]
    assert rows == [f"| g{i} | {i} |" for i in range(100)]


def test_parent_child_sections_and_document_scope():
    parsed = document(
        head("A", ["A"]),
        para("alpha " * 100, ["A"]),
        head("B", ["B"]),
        para("beta " * 100, ["B"]),
    )
    chunks, _ = run(parsed, "parent_child", {"child_size": 30, "child_overlap": 0})
    parents = [c for c in chunks if c.role == "parent"]
    assert [p.headings for p in parents] == [["A"], ["B"]]
    assert all(c.token_count <= 30 for c in chunks if c.role == "child")

    whole, _ = run(
        parsed,
        "parent_child",
        {"parent_scope": "document", "parent_size": 32, "child_size": 100, "child_overlap": 0},
    )
    assert [c.role for c in whole].count("parent") == 1
    assert whole[0].content == SourceText(parsed).text.strip()


def test_semantic_splits_at_topic_change():
    cats = " ".join(f"The cat number {i} sleeps." for i in range(12))
    cars = " ".join(f"The engine number {i} runs." for i in range(12))
    parsed = document(para(f"{cats} {cars}"))
    chunks, _ = run(parsed, "semantic", {"buffer_size": 0, "min_chunk_size": 0})
    assert [("cat" in c.content, "engine" in c.content) for c in chunks] == [
        (True, False),
        (False, True),
    ]
    one, _ = run(parsed, "semantic", {"buffer_size": 0, "min_chunk_size": 300})
    assert len(one) == 1  # groups below the minimum are merged


def test_contextual_header_is_stored_apart():
    parsed = document(
        head("Staff Handbook", ["Staff Handbook"]),
        head("Leave", ["Staff Handbook", "Leave"]),
        para("Twenty days.", ["Staff Handbook", "Leave"]),
    )
    parameters = {"base_strategy": "layout", "header_template": "{filename}: {title}\n{headings}"}
    chunks, config = run(parsed, "contextual_header", parameters)
    assert config["base_parameters"]["max_chunk_size"] == 512  # defaults are recorded
    leave = chunks[-1]
    assert leave.context_prefix == "handbook.pdf: handbook\nStaff Handbook > Leave"
    assert not leave.content.startswith("handbook.pdf")
    assert leave.embed_text == f"{leave.context_prefix}\n{leave.content}"

    long = document(head("title " * 1000, []), para("body"))
    header = run(long, "contextual_header")[0][0].context_prefix
    assert tokenizer.count_tokens(header) <= 200


def test_propositions_keep_their_passage():
    parsed = document(para("Rao joined in 2019. Rao leads security."))
    chunks, _ = run(parsed, "proposition")
    assert [(c.role, c.content) for c in chunks] == [
        ("parent", "Rao joined in 2019. Rao leads security."),
        ("child", "Rao joined in 2019."),
        ("child", "Rao leads security."),
    ]
    assert chunks[0].extra == {"model": "qwen2.5:7b-instruct", "model_revision": "r1"}
    assert chunks[1].extra["derived"] and chunks[1].parent == 0


@pytest.mark.parametrize("reply", [[], [""], "not a list", [None, 7]])
def test_unusable_model_answer_keeps_the_text(reply):
    parsed = document(para("Do not lose this."))
    chunks, _ = run(parsed, "proposition", llm=Chat(lambda _: reply))
    assert chunks[1].content == "Do not lose this."
    assert "no statements" in chunks[1].warnings[0]


def test_long_statement_is_split():
    chunks, _ = run(
        document(para("x")),
        "proposition",
        {"max_chunk_size": 16},
        llm=Chat(lambda _: ["word " * 50]),
    )
    children = [c for c in chunks if c.role == "child"]
    assert len(children) == 4 and all(c.token_count <= 16 for c in children)


@pytest.mark.parametrize(
    ("name", "parameters"),
    [
        ("layout", {"max_chunk_size": 100, "chunk_overlap": 100}),
        ("parent_child", {"child_size": 500, "parent_size": 400}),
        ("parent_child", {"child_overlap": 200}),
        ("parent_child", {"parent_overlap": 1000}),
        ("parent_child", {"parent_scope": "page"}),
        ("semantic", {"min_chunk_size": 512}),
        ("semantic", {"breakpoint_percentile": 100}),
        ("contextual_header", {"base_strategy": "proposition"}),
        ("contextual_header", {"base_strategy": "contextual_header"}),
        ("contextual_header", {"base_parameters": {"chunk_overlap": 999}}),
        ("contextual_header", {"header_template": "{title.__class__}"}),
        ("contextual_header", {"header_template": "{title:>1000000}"}),
        ("proposition", {"prompt_version": "v9"}),
        ("proposition", {"batch_size": 100}),
    ],
)
def test_invalid_settings(name, parameters):
    with pytest.raises(InvalidConfigError):
        registry.resolve(name, parameters)


def test_parent_document_scope_allows_any_parent_size():
    registry.resolve(
        "parent_child", {"parent_scope": "document", "child_size": 500, "parent_size": 32}
    )


def test_children_do_not_overlap_across_parents():
    parsed = document(para("alpha " * 300, ["A"]), para("beta " * 300, ["B"]))
    chunks, _ = run(parsed, "parent_child", {"child_size": 50, "child_overlap": 20})
    for a, b in itertools.pairwise(c for c in chunks if c.role == "child"):
        if a.parent != b.parent:
            assert a.end_char <= b.start_char


def test_heading_stays_with_a_split_table():
    parsed = document(head("Grades", ["Grades"], 1), table(100, ["Grades"], 1))
    parameters = {"max_chunk_size": 100, "keep_tables_whole": False}
    chunks, _ = run(parsed, "layout", parameters)
    assert chunks[0].content.startswith("Grades\n\n| grade | days |")
    assert chunks[0].start_char == 0 and chunks[0].block_start == 0
    assert all(c.token_count <= 100 and c.headings == ["Grades"] for c in chunks)
    whole, _ = run(parsed, "layout", {"max_chunk_size": 100})
    assert len(whole) == 1 and whole[0].content.startswith("Grades\n\n|")


def test_semantic_keeps_tables_whole_and_headings_with_their_text():
    parsed = document(
        head("Cats", ["Cats"]),
        para("The cat sleeps. The cat eats.", ["Cats"]),
        table(5, ["Cats"]),
        head("Engines", ["Engines"]),
        para("The engine runs. The engine stops.", ["Engines"]),
    )
    chunks, _ = run(parsed, "semantic", {"buffer_size": 0, "min_chunk_size": 0})
    assert any(table(5).text in c.content for c in chunks)
    assert not any(c.content.endswith("Engines") for c in chunks)


def test_title_comes_from_the_document_or_the_filename():
    blocks = [head("First section", ["First section"]), para("x", ["First section"])]
    untitled = run(document(*blocks), "contextual_header")[0][0].context_prefix
    assert untitled == "handbook\nFirst section"
    titled = document(*blocks)
    titled.title = "Staff Guide"
    assert run(titled, "contextual_header")[0][0].context_prefix.startswith("Staff Guide\n")


def test_table_padding_is_removed():
    padded = "| Grade   |   Days |\n|---------|:------:|\n| Junior  |     20 |"
    assert compact_table(padded) == "| Grade | Days |\n| --- | --- |\n| Junior | 20 |"
