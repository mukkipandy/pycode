from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma  # Needs: pip install langchain-chroma
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from typing import List

class RedundantFilterRetriever(BaseRetriever):
    embeddings: Embeddings
    chroma: Chroma

    # Note the underscore - this is the modern requirement for overriding
    def _get_relevant_documents(self, query: str) -> List[Document]:
        # calculate embeddings for the 'query' string
        emb = self.embeddings.embed_query(query)

        # return results using Max Marginal Relevance (MMR)
        return self.chroma.max_marginal_relevance_search_by_vector(
            embedding=emb,
            lambda_mult=0.8
        )

    # If you don't need async, you don't have to define aget_relevant_documents
    # in the latest version; the base class handles it.
