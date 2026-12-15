from pydantic import BaseModel, validator, ValidationError
from typing import List, Optional
from enum import Enum
import re

# Utility function to sanitize inputs
def sanitize_input(value: str) -> str:
    # Strip leading/trailing spaces and escape dangerous characters
    sanitized_value = value.strip()
    sanitized_value = re.sub(r'[^a-zA-Z0-9\s\-,./!$%^*(){}?|\[\]:;"_+\\]', '', sanitized_value)
    return sanitized_value


# Superseded request values kept working after a rename. Callers still on the old name
# -- Hero's integrations, the prebuilt frontend bundle, stored Cosmos history -- are
# mapped onto the canonical member, so only the new name is ever echoed back.
VEHICLE_ALIASES = {
    "XOOM XTEC 125": "XOOM 125",
}


class VehicleType(str, Enum):
    xtreme125 = "XTREME 125R"
    xoom125 = "XOOM 125"
    xpulse210 = "XPULSE 210"
    xtreme250 = "XTREME 250"
    splendorplus = "SPLENDOR+"
    destini125 = "DESTINI 125"

    @classmethod
    def _missing_(cls, value):
        if isinstance(value, str):
            canonical = VEHICLE_ALIASES.get(value.strip())
            if canonical is not None:
                return cls(canonical)
        return None

class LanguageSelection(str, Enum):
    english = "en"
    hindi = "hi"
    telugu = "te"
    tamil = "ta"

class StartConversationRequest(BaseModel):
    user_id: str
    bike_model: VehicleType
    language: LanguageSelection
    
    @validator('user_id', 'bike_model', 'language')
    def sanitize_fields(cls, value: str) -> str:
        return sanitize_input(value)

class StartConversationResponse(BaseModel):
    conversation_id: str
    message: str
    questions: List[str]
    timestamp: str


class MessageItem(BaseModel):
    role: str
    content: str
    
    @validator('role', 'content')
    def sanitize_fields(cls, value: str) -> str:
        return sanitize_input(value)



class SendMessageRequest(BaseModel):
    user_id: str
    conversation_id: str
    messages: List[MessageItem]
    bike_model: VehicleType
    language: LanguageSelection
    
    @validator('user_id', 'conversation_id', 'bike_model', 'language')
    def sanitize_fields(cls, value: str) -> str:
        return sanitize_input(value)


class SendMessageResponse(BaseModel):
    bot_reply: str
    citations: List[dict]
    follow_up_questions: List[str]
    timestamp: str
    conversation_id: str

class GetHistoryRequest(BaseModel):
    user_id: str
    conversation_id: str
    bike_model: VehicleType
    
    @validator('user_id', 'conversation_id', 'bike_model')
    def sanitize_fields(cls, value: str) -> str:
        return sanitize_input(value)

class CloseConversationRequest(BaseModel):
    user_id: str
    conversation_id: str
    bike_model: VehicleType
    
    @validator('user_id', 'conversation_id', 'bike_model')
    def sanitize_fields(cls, value: str) -> str:
        return sanitize_input(value)


class CloseConversationResponse(BaseModel):
    status: str
    conversation_id: str
    timestamp: str


class FeedbackRequest(BaseModel):
    user_id: str
    conversation_id: str
    bike_model: VehicleType
    rating: int
    feedback_text: str
    
    @validator('user_id', 'conversation_id', 'bike_model', 'feedback_text')
    def sanitize_fields(cls, value: str) -> str:
        return sanitize_input(value)



class FeedbackResponse(BaseModel):
    conversation_id: str
    status: str
    timestamp: str

class SuggestQuestionsRequest(BaseModel):
    user_id: str
    conversation_id: str
    bike_model: VehicleType
    language: LanguageSelection
    
    @validator('user_id', 'conversation_id', 'bike_model', 'language')
    def sanitize_fields(cls, value: str) -> str:
        return sanitize_input(value)

class SuggestQuestionsResponse(BaseModel):
    conversation_id: str
    suggested_questions: List[str]

class ListConversationsRequest(BaseModel):
    user_id: str
    bike_model: VehicleType
    
    @validator('user_id', 'bike_model')
    def sanitize_fields(cls, value: str) -> str:
        return sanitize_input(value)

class RateMessageRequest(BaseModel):
    user_id: str
    conversation_id: str
    bike_model: VehicleType
    message_id: str
    rating: str
    
    @validator('user_id', 'conversation_id', 'bike_model', 'message_id')
    def sanitize_fields(cls, value: str) -> str:
        return sanitize_input(value)


class RateMessageResponse(BaseModel):
    conversation_id: str
    message_id: str
    status: str

class MaintenanceScheduleRequest(BaseModel):
    bike_model: VehicleType
    odometer: Optional[float]

    @validator('bike_model')
    def sanitize_fields(cls, value: str) -> str:
        return sanitize_input(value)

    @validator('odometer')
    def validate_odometer(cls, value: Optional[float]) -> float:
        # An explicit null means "no reading supplied" and degrades to 0 km, i.e. the
        # first free service. Handled before the numeric guards, which raise TypeError
        # on None.
        if value is None:
            return 0.0
        # NaN and +/-Infinity are accepted by Python's JSON parser and would break the
        # repeating-cycle arithmetic, so reject them alongside negatives.
        if value != value or value in (float('inf'), float('-inf')):
            raise ValueError('odometer must be a finite number')
        if value < 0:
            raise ValueError('odometer must not be negative')
        return value

class MaintenanceItem(BaseModel):
    item: str
    status: str
    actions: List[str]
    guidance: str

class MaintenanceScheduleResponse(BaseModel):
    bike_model: str
    odometer: float
    period: str
    service_number: Optional[int]
    service_label: str
    from_km: float
    to_km: Optional[float]
    interval_km: int
    cycle_reference_km: int
    remainder_km: Optional[float]
    summary: str
    items: List[MaintenanceItem]
    timestamp: str