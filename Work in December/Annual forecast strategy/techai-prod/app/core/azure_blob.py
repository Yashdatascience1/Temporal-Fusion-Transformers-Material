import os
from azure.storage.blob import BlobSasPermissions, generate_blob_sas
from azure.core.exceptions import ResourceNotFoundError, ClientAuthenticationError, AzureError
from datetime import datetime, timedelta
from dotenv import load_dotenv
load_dotenv()

AZURE_STORAGE_ACCOUNT = os.environ.get('AZURE_STORAGE_ACCOUNT')
AZURE_CONTAINER_NAME = os.environ.get('AZURE_STORAGE_CONTAINER')
AZURE_STORAGE_KEY = os.environ.get('AZURE_STORAGE_KEY')
AZURE_STROAGE_ENDPOINT = os.environ.get('AZURE_STROAGE_ENDPOINT')

container_name_mapper = {
    "XTREME 125R": "technician-ai-knowledge-base-split",
    "XOOM 125": "technician-ai-knowledge-base-xoom125",
    "XPULSE 210": "technician-ai-knowledge-base-xpulse210",
    "XTREME 250": "technician-ai-knowledge-base-xtreme250",
    "SPLENDOR+": "technician-ai-knowledge-base-splendorplus",
    "DESTINI 125": "technician-ai-knowledge-base-destini125",
}

blob_prefix_mapper = {
    "XTREME 125R": "Xtreme 125R/ACLA/",
    "XOOM 125": "ABVF/",
    "XPULSE 210": "ACYB/",
    "XTREME 250": "ACWA/",
    "SPLENDOR+": "AAEE/",
    "DESTINI 125": "B1AY/",
}

def generate_sas_url(blob_name: str, vehicle: str):
    try:
        container_name = container_name_mapper[vehicle]
        blob_name = blob_prefix_mapper[vehicle] + blob_name
        # sas_token = generate_blob_sas(
        #     account_name=AZURE_STORAGE_ACCOUNT,
        #     container_name=container_name,
        #     blob_name=blob_name,
        #     account_key=AZURE_STORAGE_KEY,
        #     permission=BlobSasPermissions(read=True),
        #     expiry=datetime.now() + timedelta(hours=100),
        # )

        return f"https://{AZURE_STROAGE_ENDPOINT}/{container_name}/{blob_name}"

    except ResourceNotFoundError:
        return {"error": f"The specified blob '{blob_name}' was not found."}
    except ClientAuthenticationError:
        return {"error": "Authentication failed. Please check credentials."}
    except AzureError as e:
        return {"error": f"Azure error: {str(e)}"}
    except Exception as e:
        return {"error": f"Unexpected error: {str(e)}"}