from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
POLICY_DIRECTORY = REPOSITORY_ROOT / "Policy_documents"
PERSIST_DIRECTORY = REPOSITORY_ROOT / "vectorstore"
CHUNK_EXPORT_PATH = REPOSITORY_ROOT / "policy_chunks.json"
COLLECTION_NAME = "policy_documents"
POLICY_CHUNK_ID_PREFIX = "policy:"

def _markdown_text(document: Document) -> str:
    """Remove YAML frontmatter while leaving the Markdown heading structure intact."""
    return re.sub(
        r"\A---\n.*?\n---\n",
        "",
        document.page_content,
        flags=re.S,
    )


def _pdf_markdown_text(document: Document) -> str:
    """Add Markdown headings to the numbered headings extracted from a PDF."""
    text = re.sub(
        r"(?m)^\s*(\d{1,2}\.)\s+([A-Z].{2,80})$",
        r"## \1 \2",
        document.page_content,
    )
    text = re.sub(
        r"(?m)^\s*(\d{1,2}\.\d{1,2})\s+([A-Z][^.:;]{2,80})$",
        r"### \1 \2",
        text,
    )
    source = Path(str(document.metadata["source"]))
    return f"# {source.stem.replace('-', ' ').title()}\n{text}"


def _split_policy_document(
    document: Document,
    heading_splitter: MarkdownHeaderTextSplitter,
    size_splitter: RecursiveCharacterTextSplitter,
) -> list[Document]:
    """Split one policy by headings, then enforce a maximum chunk size."""
    file_type = str(document.metadata["file_type"])
    if file_type == "md":
        text = _markdown_text(document)
    elif file_type == "pdf":
        text = _pdf_markdown_text(document)
    else:
        raise ValueError(f"Unsupported policy file type: {file_type}")

    chunks: list[Document] = []
    for section in heading_splitter.split_text(text):
        heading = " > ".join(section.metadata.values())
        section_metadata = dict(document.metadata)
        section_metadata.update(section.metadata)
        section_chunks = size_splitter.create_documents(
            [section.page_content],
            metadatas=[section_metadata],
        )

        for chunk in section_chunks:
            chunk.page_content = f"{heading}\n\n{chunk.page_content}"
            chunks.append(chunk)

    return chunks


def _load_pdf_document(path: Path, source: str) -> Document:
    """Load a PDF in page order and combine its text into one document."""
    page_documents = PyPDFLoader(str(path)).load()
    if not page_documents:
        raise ValueError(f"No pages could be read from {source}")

    try:
        page_documents.sort(key=lambda document: int(document.metadata["page"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"PDF loader did not provide page numbers for {source}") from exc

    # Combine pages before chunking so a page boundary does not force a chunk boundary.
    page_texts: list[str] = []
    for page_document in page_documents:
        page_text = page_document.page_content.strip()
        if not page_text:
            continue

        # PyPDFLoader numbers pages from zero; store human-readable page numbers.
        page_number = int(page_document.metadata["page"]) + 1
        if page_texts:
            previous_text = page_texts[-1]
            joins_hyphenated_word = (
                previous_text.endswith("-")
                and page_text[0].islower()
            )
            separator = "" if joins_hyphenated_word else " "
            page_texts.append(separator)

        page_texts.append(page_text)

    if not page_texts:
        raise ValueError(f"No text could be extracted from {source}")

    metadata = dict(page_documents[0].metadata)
    metadata.pop("page", None)
    metadata.pop("page_label", None)
    metadata.update({"source": source, "file_type": "pdf"})
    return Document(page_content="".join(page_texts), metadata=metadata)


def load_policy_documents() -> list[Document]:
    """Load all policy PDFs and Markdown files with their source metadata."""
    if not POLICY_DIRECTORY.is_dir():
        raise FileNotFoundError(f"Policy directory not found: {POLICY_DIRECTORY}")

    policy_files = sorted(
        (
            path
            for path in POLICY_DIRECTORY.rglob("*")
            if path.is_file() and path.suffix.lower() in {".pdf", ".md"}
        ),
        key=lambda path: path.as_posix().casefold(),
    )
    if not policy_files:
        raise FileNotFoundError(f"No PDF or Markdown files found in {POLICY_DIRECTORY}")

    documents: list[Document] = []
    for path in policy_files:
        source = path.relative_to(REPOSITORY_ROOT).as_posix()
        if path.suffix.lower() == ".pdf":
            documents.append(_load_pdf_document(path, source))
            continue

        loaded_documents = TextLoader(str(path), encoding="utf-8").load()
        if not any(document.page_content.strip() for document in loaded_documents):
            raise ValueError(f"No text could be extracted from {source}")
        for document in loaded_documents:
            document.metadata.update({"source": source, "file_type": "md"})
            documents.append(document)

    return documents


def _chroma_metadata(metadata: dict[str, object]) -> dict[str, str | int | float | bool]:
    """Convert loader metadata values to types supported by Chroma."""
    normalized: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool)):
            normalized[key] = value
        else:
            normalized[key] = json.dumps(value, ensure_ascii=False, default=str)
    return normalized


def _chunk_ids(chunks: list[Document]) -> list[str]:
    """Generate stable IDs from each chunk's source and position within that source."""
    source_chunk_counts: dict[str, int] = {}
    ids: list[str] = []
    for chunk in chunks:
        source = str(chunk.metadata["source"])
        chunk_number = source_chunk_counts.get(source, 0)
        source_chunk_counts[source] = chunk_number + 1
        stable_key = f"{source}\0{chunk_number}".encode("utf-8")
        ids.append(
            POLICY_CHUNK_ID_PREFIX + hashlib.sha256(stable_key).hexdigest()
        )
    return ids


def _write_chunks_json(chunks: list[Document], chunk_ids: list[str]) -> None:
    """Write all chunks as an indented JSON array."""
    if len(chunks) != len(chunk_ids):
        raise ValueError("Each chunk must have exactly one ID")

    """records = [
        {
            "chunk_id": chunk_id,
            "text": chunk.page_content,
            "metadata": chunk.metadata,
        }
        for chunk, chunk_id in zip(chunks, chunk_ids)
    ]"""

    records = [
        {
            "text": chunk.page_content
        }
        for chunk, chunk_id in zip(chunks, chunk_ids)
    ]

    with CHUNK_EXPORT_PATH.open("w", encoding="utf-8", newline="\n") as output_file:
        json.dump(records, output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")


def main() -> None:
    """Load, chunk, and upsert policy documents into the persistent Chroma collection."""
    load_dotenv(REPOSITORY_ROOT / ".env")
    api_key = os.getenv("API_KEY")
    if not api_key:
        raise RuntimeError(f"API_KEY is missing from {REPOSITORY_ROOT / '.env'}")

    documents = load_policy_documents()
    heading_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "policy"),
            ("##", "section"),
            ("###", "subsection"),
        ]
    )
    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )
    chunks = [
        chunk
        for document in documents
        for chunk in _split_policy_document(
            document,
            heading_splitter,
            size_splitter,
        )
    ]
    if not chunks:
        raise ValueError("No text chunks were created from the policy documents")

    for chunk in chunks:
        chunk.metadata = _chroma_metadata(chunk.metadata)
    chunk_ids = _chunk_ids(chunks)
    _write_chunks_json(chunks, chunk_ids)
    print(f"Wrote {len(chunks)} chunks to {CHUNK_EXPORT_PATH}")

    try:
        from langchain_chroma import Chroma
    except ImportError as exc:
        raise RuntimeError(
            "Chroma dependencies are missing. Install them with "
            "`pip install -r rag/requirements.txt`."
        ) from exc

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=OpenAIEmbeddings(api_key=api_key),
        persist_directory=str(PERSIST_DIRECTORY),
        collection_metadata={"hnsw:space": "l2"},
    )

    vector_store.add_documents(documents=chunks, ids=chunk_ids)

    indexed_ids = set(vector_store.get(include=["metadatas"])["ids"])
    stale_policy_ids = [
        stored_id
        for stored_id in indexed_ids
        if stored_id.startswith(POLICY_CHUNK_ID_PREFIX)
        and stored_id not in chunk_ids
    ]
    if stale_policy_ids:
        vector_store.delete(ids=stale_policy_ids)

    final_ids = set(vector_store.get(include=["metadatas"])["ids"])
    if not set(chunk_ids).issubset(final_ids):
        raise RuntimeError("ChromaDB did not return every ingested policy chunk")

    print(
        f"Loaded {len(documents)} documents and indexed {len(chunks)} chunks "
        f"in collection '{COLLECTION_NAME}' at {PERSIST_DIRECTORY}."
    )


if __name__ == "__main__":
    main()