# Start a new conversation
## POST /api/v1/conversations/start
Request:
```json
{
  "user_id": "string",   
  "session_id": "string",
  "bike_model": "string",
  "language": "string"
}
```
Response:
```json
{
  "conversation_id": "string",
  "message": "Welcome to the chat, how can I assist you?"
  "questions": [
    "Question 1",
    "Question 2",
    "Question 3"
  ],
  "timestamp": "2025-11-05T10:15:30Z"
}
```
<hr/>
<hr/>

# Send a message to the bot
## POST /api/v1/conversations/{conversation_id}/message
```json
{
  "user_id": "string", 
  "bike_model": "string", 
  "language": "string",      
  "messages": [
    {
      "role": "user",
      "content": "content",
    },
    {
      "role": "assistant",
      "content": "bot response"
    },
    {
      "role": "user",
      "content": "question"
    } 
  ],       
  "conversation_id": "string" 
}
```
```json
{
  "bot_reply": "string",
  "citations": [
    {
      "source": "string",
      "url": "string", 
      "text": "string"    
    }
  ],
  "follow_up_questions": [
    "How can I assist you further?",
    "Would you like more information?"
  ],
  "timestamp": "2025-11-05T10:17:00Z"
}
```
<hr/>
<hr/>

# Get conversation history
## GET /api/v1/conversations/{conversation_id}/history
```json
{
  "conversation_id": "string",
  "messages": [
    {
      "role": "user",
      "content": "string",
      "timestamp": "2025-11-05T10:17:00Z"
    },
    {
      "role": "bot",
      "content": "string",
      "timestamp": "2025-11-05T10:17:05Z"
    }
  ]
}
```
<hr/>
<hr/>

# Save / Close Conversation
## POST /api/v1/conversations/{conversation_id}/close
Request:
```json
{
  "conversation_id": "string",
  "user_id": "string"
}
```
Response:
```json
{
  "conversation_id": "string",
  "status": "Closed",
  "timestamp": "2025-11-05T10:17:05Z"
}
```
<hr/>
<hr/>

# Submit Feedback
## POST /api/v1/conversations/{conversation_id}/feedback
Request:
```json
{
  "message_id": "string",
  "user_id": "string",
  "rating": 1,
  "feedback_text": "Helpful answer"
}
```
Response:
```json
{
  "conversation_id": "string",
  "status": "success",
  "timestamp": "2025-11-05T10:23:10Z"
}
```
<hr/>
<hr/>

# Suggest Follow Up Questions
## POST /api/v1/conversations/{conversation_id}/suggestions
Request:
```json
{
  "conversation_id": "string",
  "user_id": "string"
}
```
Response:
```json
{
  "conversation_id": "string",
  "suggested_questions": [
    "Do you want information on service schedules?",
    "Would you like help with warranty details?"
  ]
}
```
<hr/>
<hr/>

# List All Conversations
## GET /api/v1/users/{user_id}/conversations

(conversation_id comes in each item of the response)

<hr/>
<hr/>

# Message Rating/Correction
## POST /api/v1/conversations/{conversation_id}/message/{message_id}/rate
Request:
```json
{
  "conversation_id": "string",
  "message_id": "string",
  "user_id": "string",
  "rating": "thumbs_up / thumbs_down",
  "comment": "string"
}
```
Response:
```json
{
  "conversation_id": "string",
  "status": "ackowledged"
}
```
<hr/>
<hr/>

