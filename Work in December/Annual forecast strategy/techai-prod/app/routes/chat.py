import os
import uuid
import requests
from fastapi import APIRouter, Request, Response
from fastapi.responses import StreamingResponse

from app.services.stream_handler import stream_response_with_trigger

language_mapper = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu"
}

router = APIRouter()


@router.post("/api/chat")
async def chat(request: Request):
    data = await request.json()
    vehicle = data.get('vehicle')
    language = language_mapper[data.get("language", "Hindi")]

    if not data.get("messages", []):
        return {"error": "No messages provided"}

    message_id = str(uuid.uuid4())
    return StreamingResponse(
        stream_response_with_trigger(
            data, message_id, vehicle, language, retry=0, previous_tries=[]
        ), 
        media_type="text/event-stream"
    )


@router.get("/api/get_speech_token")
def get_speech_token():
    AZURE_ENDPOINT = os.environ.get('AZURE_SPEECH_ENDPOINT')
    AZURE_SUBSCRIPTION = os.environ.get('AZURE_SPEECH_SUBSCRIPTION')
    AZURE_REGION = os.environ.get('AZURE_SPEECH_REGION')
    url = f"{AZURE_ENDPOINT}sts/v1.0/issueToken"
    headers = {"Ocp-Apim-Subscription-Key": AZURE_SUBSCRIPTION}
    resp = requests.post(url, headers=headers)
    if resp.status_code != 200:
        return {"error": f"Failed to get token: {resp.text}"}
    return {"token": resp.text, "region": AZURE_REGION}