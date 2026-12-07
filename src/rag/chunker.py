
"""Token-based document chunking with overlap."""

from src.rag.schemas import Document, Chunk


class DocumentChunker:

    def __init__(
        self,
        tokenizer,
        chunk_size=220,
        overlap=40
    ):

        if not 0 <= overlap < chunk_size:

            raise ValueError(
                "Invalid chunk size or overlap."
            )

        self.tokenizer = tokenizer

        self.chunk_size = chunk_size

        self.overlap = overlap

    def split_document(
        self,
        document: Document
    ) -> list[Chunk]:

        encoded = self.tokenizer(
            document.text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            verbose=False
        )

        offsets = [
            (start, end)
            for start, end in encoded["offset_mapping"]
            if end > start
        ]

        if not offsets:

            return []

        chunks = []

        step = self.chunk_size - self.overlap

        for start in range(
            0,
            len(offsets),
            step
        ):

            end = min(
                start + self.chunk_size,
                len(offsets)
            )

            char_start = offsets[start][0]

            char_end = offsets[end - 1][1]

            text = document.text[
                char_start:char_end
            ]

            chunks.append(
                Chunk(
                    id=(
                        f"{document.id}-"
                        f"{len(chunks) + 1:04d}"
                    ),
                    document_id=document.id,
                    title=document.title,
                    text=text,
                    source_url=document.source_url,
                    publisher=document.publisher,
                    scope=document.scope,
                    retrieved_at=document.retrieved_at,
                    start=char_start,
                    end=char_end
                )
            )

            if end == len(offsets):

                break

        return chunks

    def split_documents(
        self,
        documents: list[Document]
    ) -> list[Chunk]:

        chunks = []

        for document in documents:

            chunks.extend(
                self.split_document(document)
            )

        return chunks
