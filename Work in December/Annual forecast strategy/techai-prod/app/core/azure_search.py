import logging
from app.core.azure_clients import get_search_client
from azure.search.documents.models import QueryType, QueryCaptionResult
from typing import List, cast
from app.models.document import Document
from app.core.embeddings import compute_text_embedding

async def perform_azure_search(query, vehicle, message_id, top=5):
    try:
        vectors = compute_text_embedding(query)
        search_client = get_search_client(vehicle)
        
        async with search_client as client:
            results = await client.search(
                search_text=query,
                query_type=QueryType.SEMANTIC,
                query_language='en-us',
                query_speller="lexicon",
                semantic_configuration_name="my-semantic-config",
                top=top,
                query_caption="extractive|highlight-false",
                vector_queries=vectors,
            )

            documents = []
            async for page in results.by_page():
                async for document in page:
                    documents.append(
                        Document(
                            id=document.get("parent_id"),
                            content=document.get("chunk"),
                            embedding=document.get("vector"),
                            category=document.get("header_1"),
                            sourcepage=document.get("title"),
                            captions=cast(List[QueryCaptionResult], document.get("@search.captions")),
                            score=document.get("@search.score"),
                            reranker_score=document.get("@search.reranker_score"),
                        )
                    )
            documents = sorted(documents, key=lambda x: x.reranker_score, reverse=True)
            citations = list(set([doc.sourcepage for doc in documents if doc.sourcepage and doc.score > 0 and doc.reranker_score > 1.7]))
            sources_content = [doc.content for doc in documents if doc.content and doc.score > 0 and doc.reranker_score > 1.7]
            content = "\n\n".join(sources_content) + "Citations:" + "\n\n".join(citations)
    except Exception as e:
        logging.error(f"| {message_id} | Error during Azure Search: {e}")
        citations, content =  [], ""
    return citations, content
