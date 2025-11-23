from enum import StrEnum
from pathlib import Path

import psycopg2
from psycopg2.extras import RealDictCursor

from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.utils.text import chunk_text


class SearchMode(StrEnum):
    EUCLIDIAN_DISTANCE = "euclidean"  # Euclidean distance (<->)
    COSINE_DISTANCE = "cosine"  # Cosine distance (<=>)


class TextProcessor:
    """Processor for text documents that handles chunking, embedding, storing, and retrieval"""

    def __init__(self, embeddings_client: DialEmbeddingsClient, db_config: dict):
        self.embeddings_client = embeddings_client
        self.db_config = db_config

    def _get_connection(self):
        """Get database connection"""
        return psycopg2.connect(
            host=self.db_config["host"],
            port=self.db_config["port"],
            database=self.db_config["database"],
            user=self.db_config["user"],
            password=self.db_config["password"],
        )

    # provide method `process_text_file` that will:
    #   - apply file name, chunk size, overlap, dimensions and bool of the table should be truncated
    #   - truncate table with vectors if needed
    #   - load content from file and generate chunks (in `utils.text` present `chunk_text` that will help do that)
    #   - generate embeddings from chunks
    #   - save (insert) embeddings and chunks to DB
    #       hint 1: embeddings should be saved as string list
    #       hint 2: embeddings string list should be casted to vector ({embeddings}::vector)
    def process_text_file(
        self,
        file_path: str,
        chunk_size: int = 150,
        overlap: int = 40,
        dimensions: int = 1536,
        truncate: bool = False,
    ) -> None:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {file_path}")

        document_name = path.name

        with self._get_connection() as conn:
            with conn.cursor() as cur:
                if truncate:
                    cur.execute("TRUNCATE TABLE vectors;")

                text = path.read_text(encoding="utf-8")
                chunks = chunk_text(text, chunk_size, overlap)

                if not chunks:
                    return

                embeddings = self.embeddings_client.get_embeddings(
                    chunks, dimensions=dimensions
                )

                for idx, chunk in enumerate(chunks):
                    embedding_vector = embeddings.get(idx)
                    if embedding_vector is None:
                        continue

                    # pgvector expects a string in the form '[v1,v2,...]'
                    embedding_str = "[" + ",".join(str(v) for v in embedding_vector) + "]"

                    cur.execute(
                        """
                        INSERT INTO vectors (document_name, text, embedding)
                        VALUES (%s, %s, %s::vector)
                        """,
                        (document_name, chunk, embedding_str),
                    )

    # provide method `search` that will:
    #   - apply search mode, user request, top k for search, min score threshold and dimensions
    #   - generate embeddings from user request
    #   - search in DB relevant context
    #     hint 1: to search it in DB you need to create just regular select query
    #     hint 2: Euclidean distance `<->`, Cosine distance `<=>`
    #     hint 3: You need to extract `text` from `vectors` table
    #     hint 4: You need to filter distance in WHERE clause
    #     hint 5: To get top k use `limit`
    def search(
        self,
        mode: SearchMode,
        user_request: str,
        top_k: int = 5,
        min_score: float = 0.5,
        dimensions: int = 1536,
    ) -> list[str]:
        if not user_request:
            return []

        embeddings = self.embeddings_client.get_embeddings(
            [user_request], dimensions=dimensions
        )
        query_embedding = embeddings.get(0)
        if query_embedding is None:
            return []

        embedding_str = "[" + ",".join(str(v) for v in query_embedding) + "]"

        if mode == SearchMode.EUCLIDIAN_DISTANCE:
            operator = "<->"
        else:
            operator = "<=>"

        sql = f"""
            SELECT text, distance
            FROM (
                SELECT text, embedding {operator} %s::vector AS distance
                FROM vectors
            ) AS sub
            WHERE distance <= %s
            ORDER BY distance
            LIMIT %s
        """

        with self._get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(sql, (embedding_str, min_score, top_k))
                rows = cur.fetchall()

        # Return only the text chunks (context) in order of relevance
        return [row["text"] for row in rows]
