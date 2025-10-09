from qdrant_client import QdrantClient, models

# This constant must match the output dimension of your embedding model.
EXPECTED_VECTOR_SIZE = 384

class QdrantStorage:
    def __init__(self, url="http://localhost:6333", collection="docs"):
        self.client = QdrantClient(url=url, timeout=30)
        self.collection = collection

        # This new logic is more robust and explicit, preventing conflict errors.
        collection_exists = self.client.collection_exists(collection_name=self.collection)

        if collection_exists:
            # If the collection exists, check if its configuration is correct.
            collection_info = self.client.get_collection(collection_name=self.collection)
            # --- THE FIX IS HERE ---
            # The attribute to access vector config has been updated in the client library.
            if collection_info.config.params.vectors.size != EXPECTED_VECTOR_SIZE:
                # If the vector size is wrong, delete the old collection.
                self.client.delete_collection(collection_name=self.collection)
                # And create a new one with the correct settings.
                self.client.create_collection(
                    collection_name=self.collection,
                    vectors_config=models.VectorParams(
                        size=EXPECTED_VECTOR_SIZE,
                        distance=models.Distance.COSINE
                    ),
                )
        else:
            # If the collection doesn't exist at all, create it.
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(
                    size=EXPECTED_VECTOR_SIZE,
                    distance=models.Distance.COSINE
                ),
            )

    def upsert(self, ids: list[str], vectors: list[list[float]], payloads: list[dict]):
        """Upserts vectors and their payloads into the collection."""
        self.client.upsert(
            collection_name=self.collection,
            points=models.Batch(
                ids=ids,
                vectors=vectors,
                payloads=payloads,
            ),
            wait=True,
        )

    def search(self, query_vector: list[float], top_k: int = 5) -> dict:
        """Searches for the top_k most similar vectors."""
        hits = self.client.search(
            collection_name=self.collection,
            query_vector=query_vector,
            with_payload=True,
            limit=top_k,
        )
        contexts = [h.payload.get("text", "") for h in hits]
        sources = list(set(h.payload.get("source", "") for h in hits))
        return {"contexts": contexts, "sources": sources}

