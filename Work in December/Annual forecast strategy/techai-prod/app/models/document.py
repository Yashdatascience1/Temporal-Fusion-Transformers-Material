from dataclasses import dataclass
from typing import Optional, List
from azure.search.documents.models import QueryCaptionResult

@dataclass
class Document:
    id: Optional[str]
    content: Optional[str]
    embedding: Optional[List[float]]
    category: Optional[str]
    sourcepage: Optional[str]
    captions: List[QueryCaptionResult]
    score: Optional[float] = None
    reranker_score: Optional[float] = None
