import re
import json
import uuid
import time
import asyncio
import logging
from app.config import DATA_PREFIX
from app.core.azure_clients import client
from app.core.azure_search import perform_azure_search
from app.core.azure_blob import generate_sas_url
from app.core.utils import write_data
from app.services.prompts import get_reply_prompt, get_response_prompt, get_rephrase_user_query_prompt, get_llm_translation_prompt

# --- Set up logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(name)s - %(message)s', encoding="utf-8")
# Disable HTTP request logging for all known Azure-related libraries:
logging.getLogger('azure.core').setLevel(logging.WARNING)  # General Azure core logs
logging.getLogger('azure.ai').setLevel(logging.WARNING)  # Azure AI logs (OpenAI SDK, etc.)
logging.getLogger('azure.search.documents').setLevel(logging.WARNING)  # Azure Search logs
logging.getLogger('azure.core.pipeline.policies.http_logging_policy').setLevel(logging.CRITICAL)  # HTTP requests policy
logging.getLogger('aiohttp').setLevel(logging.WARNING)  # Aiohttp HTTP request logs
logging.getLogger('urllib3').setLevel(logging.WARNING)  # Requests/urllib3 logs
logging.getLogger('requests').setLevel(logging.WARNING)  # For requests/urllib3-based libraries
logging.getLogger('azure').setLevel(logging.CRITICAL)  # Catch all Azure SDK logs
logging.getLogger('requests').setLevel(logging.CRITICAL)  # Catch all requests library logs
logging.getLogger('urllib3').setLevel(logging.CRITICAL)  # Catch all urllib3 logs
logging.getLogger('httpx').setLevel(logging.CRITICAL)  # Catch all urllib3 logs


# --- Rephrase helper ---
def rephrase_user_query(conversation, text: str, vehicle: str, previous_tries: list) -> str:
    """Translate text once between languages using Azure OpenAI."""
    rephrase_prompt = get_rephrase_user_query_prompt(conversation, vehicle, text, previous_tries)
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=rephrase_prompt,
            temperature=0.0,
            stream=False
        )
        rephrased_text = response.choices[0].message.content.strip()
        return rephrased_text
    except Exception as e:
        logging.error(f"Error in rephrase_user_query: {e}")
        raise

# --- Translation helper ---
def translate_text(text: str, source_lang: str, target_lang: str) -> str:
    """Translate text once between languages using Azure OpenAI."""
    translation_prompt = get_llm_translation_prompt(source_lang, target_lang, text)
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=translation_prompt,
            temperature=0.0,
            stream=False
        )
        translated_text = response.choices[0].message.content.strip()
        return translated_text
    except Exception as e:
        logging.error(f"Error in translate_text: {e}")
        raise


def get_prompt_after_modifying_last_user_message(vehicle, messages, new_content):
    reply_prompt = get_reply_prompt(vehicle)
    prompt = reply_prompt + messages
    user_query = messages[-1]["content"]
    
    translated_prompt = []
    for p in prompt:
        if p['role'] == 'action':
            continue
        if p["content"] == user_query:
            translated_prompt.append({"role": p["role"], "content": new_content})
        else:
            translated_prompt.append(p)
    return translated_prompt

def check_if_conversation_history_is_enough_to_answer(message_id, messages):
    initial_response = ""
    try:
        first_response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            temperature=0,
            stream=False
        )
        initial_response = first_response.choices[0].message.content
        logging.info(f"| {message_id} | First response from GPT: {initial_response}")
    except Exception as e:
        logging.error(f"| {message_id} | Error in first GPT pass: {e}")
        return "AI Search"
    return initial_response

def generate_llm_response(user_query, rephrased_query, content, vehicle, message_id):
    logging.info(f"| {message_id} | \n")
    logging.info("**"*50)
    logging.info(f"| {message_id} | Starting to stream response...")
    try:
        llm_response = client.chat.completions.create(
            model="gpt-4o",
            messages=get_response_prompt(user_query, rephrased_query, content, vehicle),
            temperature=0,
            stream=False
        )
        llm_answer = llm_response.choices[0].message.content
        return llm_answer
    except Exception as e:
        logging.error(f"| {message_id} | Error during streaming search response: {e}")
        return ""

def handle_query_translation(language, user_query):
    if language == "English":
        translated_query = user_query
    else:
        translated_query = translate_text(user_query, language, "English")
    return translated_query

import re

def format_filename(filename):
    # Match pattern 1: Format like 01_GENERAL INFORMATION_ABVF_part1_pages1-7.pdf
    pattern1 = r"(\d+_[^_]+_[^_]+)_part(\d+)_pages(\d+)-(\d+)\.pdf"
    match1 = re.match(pattern1, filename)
    if match1:
        base_name = match1.group(1)  # The main part of the filename
        part_number = match1.group(2)
        start_page = match1.group(3)
        end_page = match1.group(4)
        # Create the formatted string outside the filename
        formatted_filename = f"{base_name}.pdf"
        formatted_text = f"Part {part_number}: Pages {start_page}-{end_page}"
        return f"{formatted_filename} - {formatted_text}"

    # Match pattern 2: Format like 23_VEHICLE COMMUNICATION INTERFACE (VCI)_ACLA_part_2.pdf
    pattern2 = r"(\d+_[^_]+_[^_]+)_part_?(\d+)\.pdf"
    match2 = re.match(pattern2, filename)
    if match2:
        base_name = match2.group(1)  # The main part of the filename
        part_number = match2.group(2)
        # Create the formatted string outside the filename
        formatted_filename = f"{base_name}.pdf"
        formatted_text = f"Part {part_number}"
        return f"{formatted_filename} - {formatted_text}"

    # Match pattern 3: Format like 23_VEHICLE COMMUNICATION INTERFACE (VCI)_ACLA_page23.pdf
    pattern3 = r"(\d+_[^_]+_[^_]+)-page(\d+)\.pdf"
    match3 = re.match(pattern3, filename)
    if match3:
        base_name = match3.group(1)  # The main part of the filename
        page_number = match3.group(2)
        # Create the formatted string outside the filename
        formatted_filename = f"{base_name}.pdf"
        formatted_text = f"Page {page_number}"
        return f"{formatted_filename} - {formatted_text}"

    # If the filename does not match any known pattern, return it unchanged
    return filename

async def stream_response_with_trigger(data, message_id, vehicle, language: str = "English", retry: int = 0, previous_tries: list = []):
    target_phrase = "AI Search"
    messages = [{'role': m['role'], 'content': m['content']} for m in data.get("messages", []) if m.get('content')]
    user_query = messages[-1]["content"]
    flag = True
    if retry == 0:  # Yield the initial action only if it's not recursive
        yield f"{DATA_PREFIX}{json.dumps({'id': message_id, 'type': 'action', 'data': 'Processing User Query'})}\n"
    logging.info(f"| {message_id} | Received user query: {user_query}")

    # Step 1: Translate user query → English
    translated_query = handle_query_translation(language, user_query)
    logging.info(f"| {message_id} | Translated user query to English: {translated_query}")

    # Step 2: Update last user message in prompt
    initial_trigger_prompt = get_prompt_after_modifying_last_user_message(vehicle, messages, translated_query)

    # Step 2: First GPT pass
    if retry == 0:  # Yield the action for GPT pass only if it's not recursive
        yield f"{DATA_PREFIX}{json.dumps({'id': message_id, 'type': 'action', 'data': 'Looking Up Conversation History'})}\n"
    llm_response = check_if_conversation_history_is_enough_to_answer(message_id, initial_trigger_prompt)


    # Step 3: Check for Azure Search trigger
    if target_phrase.lower() not in llm_response.lower():
        citations = []
        logging.info(f"| {message_id} | No Azure Search trigger detected.")
        if language != "English":
            llm_response = translate_text(llm_response, "English", language)
    else:
        logging.info(f"| {message_id} | Triggering Azure Search...")
        # Rephrase user query for better search results
        yield f"{DATA_PREFIX}{json.dumps({'id': message_id, 'type': 'action', 'data': 'Rephrasing User Query for Search'})}\n"
        rephrased_query = rephrase_user_query(messages, translated_query, vehicle, previous_tries)
        logging.info(f"| {message_id} | Rephrased query for search: {rephrased_query}")

        yield f"{DATA_PREFIX}{json.dumps({'id': message_id, 'type': 'action', 'data': 'Triggering Azure Search'})}\n"
        citations, content = await perform_azure_search(rephrased_query, vehicle, message_id)
        logging.info(f"| {message_id} | Azure Search completed with citations: {len(citations)}")

        yield f"{DATA_PREFIX}{json.dumps({'id': message_id, 'type': 'action', 'data': 'Generating Response'})}\n"
        llm_response = generate_llm_response(user_query, rephrased_query, content, vehicle, message_id)

        if 'formulate a response to the query' in llm_response and retry < 3:
            yield f"{DATA_PREFIX}{json.dumps({'id': message_id, 'type': 'action', 'data': f'Failed to generate Response, retrying({retry + 1})...'})}\n"
            retry += 1
            flag = False
            previous_tries.append(rephrased_query)
            async for chunk in stream_response_with_trigger(data, message_id, vehicle, language, retry, previous_tries):
                yield chunk
            return

        if language != 'English':
            yield f"{DATA_PREFIX}{json.dumps({'id': message_id, 'type': 'action', 'data': 'Translating response to User Language'})}\n"
            # Translate back to user language
            llm_response = translate_text(llm_response, "English", language)

    # Step 4: Add structured components
    blob_links = [generate_sas_url(i, vehicle) for i in citations]
    formatted_citations = [format_filename(f) for f in citations]

    structured_parts = [
        {"type": "conversation_id", "data": message_id},
        {"type": "response", "data": llm_response},
        {"type": "suggested_questions", "data": []}]
    if flag:
        yield f"{DATA_PREFIX}{json.dumps({'id': message_id, 'type': 'action', 'data': 'Response Generated'})}\n"
        structured_parts.append({"type": "sources", "data": {"nodes": [{"id": f, "url": c} for f, c in zip(formatted_citations, blob_links)]}})
    for item in structured_parts:
        async for chunk in write_data(item):
            yield chunk

    # Step 5: Done
    logging.info(f"| {message_id} | {llm_response}")
    logging.info(f"| {message_id} | Streaming completed")
    logging.info("**"*50)
    logging.info("\n")
    logging.info("\n")
    yield f"{DATA_PREFIX}[DONE]\n\n"
