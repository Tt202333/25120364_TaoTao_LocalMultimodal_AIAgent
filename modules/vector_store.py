#ChromaDB 数据库操作

import chromadb
import uuid
from chromadb.utils import embedding_functions


class VectorStore:
    def __init__(self):
        # 本地持久化存储
        self.client = chromadb.PersistentClient(path="./chroma_db")
        self.doc_collection = self.client.get_or_create_collection("documents")
        self.img_collection = self.client.get_or_create_collection("images")

    def add_document(self, embedding, metadata, doc_id):
        self.doc_collection.add(
            embeddings=[embedding],
            metadatas=[metadata],
            ids=[doc_id]
        )

    def search_docs(self, query_embedding, n_results=3):
        return self.doc_collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )

    def add_image(self, embedding, metadata, img_id):
        self.img_collection.add(
            embeddings=[embedding],
            metadatas=[metadata],
            ids=[img_id]
        )

    def search_images(self, query_embedding, n_results=3):
        return self.img_collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
    