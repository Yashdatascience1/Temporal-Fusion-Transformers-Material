import os
from openai import AzureOpenAI
from azure.search.documents.aio import SearchClient
from azure.core.credentials import AzureKeyCredential
from dotenv import load_dotenv
load_dotenv()

AZURE_OPENAI_API_KEY = os.environ.get('AZURE_OPENAI_API_KEY')
AZURE_OPENAI_API_VERSION = os.environ.get('AZURE_OPENAI_API_VERSION')
AZURE_OPENAI_ENDPOINT = os.environ.get('AZURE_OPENAI_ENDPOINT')

AZURE_SEARCH_ENDPOINT = os.environ.get('AZURE_SEARCH_ENDPOINT')
AZURE_SEARCH_KEY = os.environ.get('AZURE_SEARCH_KEY')

index_name_mapper = {
    "XTREME 125R": "technician-ai-multimodal-index-layout",
    "XOOM 125": "technician-ai-xoom125-index-layout",
    "XPULSE 210": "technician-ai-xpulse210-index-layout",
    "XTREME 250": "technician-ai-xtreme250-index-layout",
    "SPLENDOR+": "technician-ai-splendorplus-index-layout",
    "DESTINI 125": "technician-ai-destini125-index-layout",
}

client = AzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
)



def get_search_client(vehicle):
    index_name = index_name_mapper[vehicle]
    return SearchClient(
    endpoint=AZURE_SEARCH_ENDPOINT,
    index_name=index_name,
    credential=AzureKeyCredential(AZURE_SEARCH_KEY),
)