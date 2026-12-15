import os
import uuid
import json
import aiohttp
from datetime import datetime, timezone
from fastapi import APIRouter, Request, Response,  Depends

from app.models import backend as backend_models
from app.services.backend_questions import BIKE_START_QUESTIONS
from app.services.maintenance_schedule import get_maintenance_schedule
from app.services.bot_response import bot_response, get_follow_up_questions
from app.core.azure_cosmos import (
    save_conversation_history,
    get_conversation_history,
    rate_message,
    get_conversation_ids_by_user
)
from app.rate_limiter import InMemoryRateLimiter

language_mapper = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu"
}


router = APIRouter()
rate_limiter = InMemoryRateLimiter(limit=50, window_seconds=60)

@router.post("/api/v1/supportedBikeModels")
def get_supported_bike_models(request: Request, limiter: InMemoryRateLimiter = Depends(rate_limiter)):
    # return [{"bikeModelName": "XTREME 125R"}, {"bikeModelName": "XOOM 125"}]
    return [{"bikeModelName": "XTREME 125R"}, {"bikeModelName": "XOOM 125"}, {"bikeModelName": "XPULSE 210"}, {"bikeModelName": "XTREME 250"}, {"bikeModelName": "SPLENDOR+"}, {"bikeModelName": "DESTINI 125"}]


@router.post("/api/v1/supportedLanguages")
def get_supported_languages(request: Request, limiter: InMemoryRateLimiter = Depends(rate_limiter)):
    return [{"key": key, "value": value} for key, value in language_mapper.items()]

# -----------------------------------------------------
# 1. Start a New Conversation
# -----------------------------------------------------
@router.post("/api/v1/conversations/start",response_model=backend_models.StartConversationResponse)
def start_conversation(request: backend_models.StartConversationRequest, limiter: InMemoryRateLimiter = Depends(rate_limiter)):
    conversation_id = str(uuid.uuid4())
    bike_model = request.bike_model
    questions = BIKE_START_QUESTIONS.get(bike_model, [])
    
    return backend_models.StartConversationResponse(
        conversation_id=conversation_id,
        message="Welcome to the chat, how can I assist you?",
        questions=questions,
        timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )

# -----------------------------------------------------
# 2. Send Message
# -----------------------------------------------------
@router.post("/api/v1/conversations/message",response_model=backend_models.SendMessageResponse)
async def send_message(request: backend_models.SendMessageRequest, limiter: InMemoryRateLimiter = Depends(rate_limiter)):
    vehicle = request.bike_model
    language = language_mapper[request.language]
    # Save messages
    data = json.loads(request.json())
    user_id = data['user_id']
    conversation_id = data['conversation_id']
    
    async with aiohttp.ClientSession() as session:
        bot_reply, citations, citations_content = await bot_response(data, conversation_id, vehicle, language, retry=0, previous_tries=None)
    
    conversation = [{'role': m['role'], 'content': m['content']} for m in data.get("messages", []) if m.get('content')]
    conversation.append({'role': 'assistant', 'content': bot_reply})
    follow_up_questions = get_follow_up_questions(conversation, vehicle, language, citations_content)

    # Insert to cosmos DB
    save_conversation_history(user_id, conversation_id, conversation, vehicle)

    return backend_models.SendMessageResponse(
        bot_reply=bot_reply,
        citations=citations,
        follow_up_questions=json.loads(str(follow_up_questions)),
        timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        conversation_id=conversation_id
    )

# -----------------------------------------------------
# 3. Get Conversation History
# -----------------------------------------------------
@router.post("/api/v1/conversations/history")
def get_history(request: backend_models.GetHistoryRequest, limiter: InMemoryRateLimiter = Depends(rate_limiter)):
    conversation_id = request.conversation_id
    conversation = get_conversation_history(request.user_id, conversation_id, request.bike_model)

    return {
        "conversation_id": conversation_id,
        "messages": conversation.get("conversation_history", []) if conversation else [],
        "timestamp": conversation.get("timestamp", "") if conversation else ""
    }
    
# -----------------------------------------------------
# 4. Close Conversation
# -----------------------------------------------------
@router.post("/api/v1/conversations/close",response_model=backend_models.CloseConversationResponse)
def close_conversation(request: backend_models.CloseConversationRequest, limiter: InMemoryRateLimiter = Depends(rate_limiter)):
    user_id = request.user_id
    vehicle = request.bike_model
    conversation_id = request.conversation_id

    conversation = get_conversation_history(request.user_id, conversation_id, request.bike_model)
    conversation_history = conversation.get("conversation_history", []) if conversation else []
    save_conversation_history(user_id, conversation_id, conversation_history, vehicle, status='closed')
    
    return backend_models.CloseConversationResponse(
        conversation_id=conversation_id,
        status="Conversation closed",
        timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )
    
# -----------------------------------------------------
# 5. Submit Feedback
# -----------------------------------------------------
@router.post("/api/v1/conversations/feedback", response_model=backend_models.FeedbackResponse)
def submit_feedback(request: backend_models.FeedbackRequest, limiter: InMemoryRateLimiter = Depends(rate_limiter)):
    user_id = request.user_id
    vehicle = request.bike_model
    conversation_id = request.conversation_id
    rating = request.rating
    feedback_text = request.feedback_text
    feedback = {
        "rating": rating,
        "feedback_text": feedback_text,
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    }
    conversation = get_conversation_history(request.user_id, conversation_id, request.bike_model)
    conversation_history = conversation.get("conversation_history", []) if conversation else []
    save_conversation_history(user_id, conversation_id, conversation_history, vehicle, status='closed', feedback=feedback)

    return backend_models.FeedbackResponse(
        conversation_id=conversation_id,
        status="Feedback Registered",
        timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )
    
# -----------------------------------------------------
# 6. Suggest Follow-Up Questions
# -----------------------------------------------------
@router.post("/api/v1/conversations/suggestions", response_model=backend_models.SuggestQuestionsResponse)
def suggest_questions(request: backend_models.SuggestQuestionsRequest, limiter: InMemoryRateLimiter = Depends(rate_limiter)):
    user_id = request.user_id
    vehicle = request.bike_model
    conversation_id = request.conversation_id
    language = language_mapper.get(request.language, "English")
    
    conversation = get_conversation_history(user_id, conversation_id, vehicle)
    conversation_history = conversation.get("conversation_history", []) if conversation else []
    follow_up_questions = get_follow_up_questions(conversation_history, vehicle, language, citations_content=[])
    
    
    return backend_models.SuggestQuestionsResponse(
        conversation_id=conversation_id,
        suggested_questions=follow_up_questions
    )

# -----------------------------------------------------
# 7. List All Conversations for User
# -----------------------------------------------------
@router.post("/api/v1/conversations")
def list_conversations(request: backend_models.ListConversationsRequest, limiter: InMemoryRateLimiter = Depends(rate_limiter)):
    convos = get_conversation_ids_by_user(request.user_id, request.bike_model)

    return {
        "conversations": convos
        }

# -----------------------------------------------------
# 8. Message Rating / Correction
# -----------------------------------------------------
@router.post("/api/v1/conversations/message/rate", response_model=backend_models.RateMessageResponse)
def provide_message_rating(request: backend_models.RateMessageRequest, limiter: InMemoryRateLimiter = Depends(rate_limiter)):
    user_id = request.user_id
    vehicle = request.bike_model
    conversation_id = request.conversation_id
    message_id = request.message_id
    rating = request.rating
    
    rate_message(user_id, conversation_id, message_id, rating, vehicle)
    
    return backend_models.RateMessageResponse(
        conversation_id=conversation_id,
        message_id=message_id,
        status="Rating Registered",
        timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )

# -----------------------------------------------------
# 9. Maintenance Schedule
# -----------------------------------------------------
@router.post("/api/v1/maintenanceSchedule", response_model=backend_models.MaintenanceScheduleResponse)
def maintenance_schedule(request: backend_models.MaintenanceScheduleRequest, limiter: InMemoryRateLimiter = Depends(rate_limiter)):
    bike_model = request.bike_model
    odometer = request.odometer

    result = get_maintenance_schedule(bike_model, odometer)

    return backend_models.MaintenanceScheduleResponse(
        bike_model=bike_model,
        odometer=odometer,
        timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        **result
    )