"""Fixed, recursive and sentence chunking."""

import itertools
import random

import pytest

from app.core.exceptions import InvalidConfigError
from app.ingestion import tokenizer
from app.ingestion.chunkers import registry
from app.ingestion.chunkers.base import MAX_EMBED_TOKENS, SourceText
from app.ingestion.chunkers.sentence import split_sentences
from app.ingestion.models import Block, ParsedDocument

WORDS = "leave policy employee unbelievably e-mail 3.14 naïve 休暇 the a of. and? stop!".split()


def document(*blocks):
    built = [b if isinstance(b, Block) else Block(type="paragraph", text=b) for b in blocks]
    return ParsedDocument(parser_name="test", parser_version="1", blocks=built)


def random_document(seed):
    rng = random.Random(seed)
    blocks = []
    for _ in range(rng.randint(1, 12)):
        words = rng.choices(WORDS, k=rng.choice([1, 5, 40, 300]))
        glue = rng.choice([" ", " ", ". ", "\n"])
        blocks.append(glue.join(words))
    if seed % 5 == 0:
        blocks.append("x" * 3000)  # one enormous word
        blocks.append("-" * 3000)  # thousands of tokens with no separator
    return document(*blocks)


CONFIGS = [
    ("fixed", {"chunk_size": 16, "chunk_overlap": 0}),
    ("fixed", {"chunk_size": 64, "chunk_overlap": 20}),
    ("fixed", {"chunk_size": 100, "chunk_overlap": 99}),
    ("fixed", {"chunk_size": 200, "chunk_overlap": 30, "unit": "characters"}),
    ("fixed", {"chunk_size": 8000, "chunk_overlap": 0, "unit": "characters"}),
    ("recursive", {"chunk_size": 16, "chunk_overlap": 0}),
    ("recursive", {"chunk_size": 64, "chunk_overlap": 20}),
    ("recursive", {"chunk_size": 100, "chunk_overlap": 99}),
    ("recursive", {}),
    ("sentence", {"sentences_per_chunk": 1, "overlap_sentences": 0, "max_chunk_size": 16}),
    ("sentence", {"sentences_per_chunk": 5, "overlap_sentences": 4, "max_chunk_size": 64}),
    ("sentence", {}),
]


@pytest.mark.parametrize(("name", "parameters"), CONFIGS)
@pytest.mark.parametrize("seed", range(12))
def test_invariants(name, parameters, seed):
    parsed = random_document(seed)
    _, config = registry.resolve(name, parameters)
    chunks = registry.chunk_document(parsed, name, config)
    text = SourceText(parsed).text

    covered = bytearray(len(text))
    for chunk in chunks:
        assert chunk.content == text[chunk.start_char : chunk.end_char]
        assert chunk.content.strip() == chunk.content != ""
        assert chunk.token_count <= MAX_EMBED_TOKENS
        covered[chunk.start_char : chunk.end_char] = b"\1" * (chunk.end_char - chunk.start_char)
    assert all(covered[i] or text[i].isspace() for i in range(len(text))), "text was lost"
    assert all(a.start_char < b.start_char for a, b in itertools.pairwise(chunks))
    assert chunks == registry.chunk_document(parsed, name, config)  # deterministic

    limit = config.get("max_chunk_size") or config["chunk_size"]
    if config.get("unit") == "characters":
        assert all(len(c.content) <= limit for c in chunks)
    else:
        # Cutting inside an enormous word can cost a token or two when recounted.
        slack = 2 if seed % 5 == 0 else 0
        assert max(c.token_count for c in chunks) <= limit + slack


@pytest.mark.parametrize("name", ["fixed", "recursive"])
def test_overlap_amount(name):
    parsed = document(" ".join(f"w{i % 10}" for i in range(400)))
    text = SourceText(parsed).text
    for overlap in (0, 10, 30):
        chunks = registry.chunk_document(
            parsed, name, {"chunk_size": 100, "chunk_overlap": overlap}
        )
        for left, right in itertools.pairwise(chunks):
            shared = text[right.start_char : left.end_char]
            assert overlap - 2 <= tokenizer.count_tokens(shared) <= overlap


def test_recursive_keeps_paragraphs_whole():
    paragraphs = [f"Paragraph {i}. " + " ".join(["leave policy"] * 20) for i in range(6)]
    chunks = registry.chunk_document(
        document(*paragraphs), "recursive", {"chunk_size": 100, "chunk_overlap": 0}
    )
    pairs = zip(paragraphs[::2], paragraphs[1::2], strict=True)
    assert [c.content for c in chunks] == [f"{a}\n\n{b}" for a, b in pairs]


def test_sentence_boundaries_and_overlap():
    text = "Dr. Rao wrote this, e.g. today. It has 3.14 parts! Does it? Yes. 休暇です。次の文。"
    parsed = document(text)
    source = SourceText(parsed)
    sentences = [source.text[a:b].strip() for a, b in split_sentences(source)]
    assert sentences == [
        "Dr. Rao wrote this, e.g. today.",
        "It has 3.14 parts!",
        "Does it?",
        "Yes.",
        "休暇です。",
        "次の文。",
    ]
    chunks = registry.chunk_document(
        parsed, "sentence", {"sentences_per_chunk": 3, "overlap_sentences": 1}
    )
    assert [c.content.split()[0] for c in chunks] == ["Dr.", "Does", "休暇です。次の文。"]


def test_source_references():
    parsed = document(
        Block(type="heading", text="Leave", page=1, headings=["Leave"]),
        Block(type="paragraph", text="alpha " * 30, page=1, headings=["Leave"]),
        Block(type="table", text="| a |\n|---|\n| 1 |", page=2, headings=["Leave", "Grades"]),
    )
    chunks = registry.chunk_document(parsed, "recursive", {"chunk_size": 40, "chunk_overlap": 0})
    assert chunks[0].pages == [1] and chunks[0].headings == ["Leave"]
    assert chunks[-1].pages == [2] and chunks[-1].headings == ["Leave", "Grades"]
    assert chunks[-1].block_types == ["table"] and chunks[-1].block_start == 2


def test_defaults():
    name, config = registry.resolve(None, None)
    assert name == "recursive"
    assert (config["chunk_size"], config["chunk_overlap"]) == (512, 64)
    assert registry.resolve(None, {"chunk_size": 300})[1]["chunk_size"] == 300


@pytest.mark.parametrize(
    ("name", "parameters"),
    [
        ("magic", None),
        ("fixed", {"chunk_size": 100, "chunk_overlap": 100}),
        ("fixed", {"chunk_size": 1801}),
        ("fixed", {"chunk_size": 8}),
        ("fixed", {"unit": "words"}),
        ("recursive", {"chunk_overlap": -1}),
        ("recursive", {"separators": [""]}),
        ("recursive", {"size": 100}),
        ("sentence", {"sentences_per_chunk": 2, "overlap_sentences": 2}),
        ("sentence", {"max_chunk_size": 5000}),
    ],
)
def test_invalid_settings(name, parameters):
    with pytest.raises(InvalidConfigError):
        registry.resolve(name, parameters)
