import os
import datetime
from azure.cosmos import CosmosClient, PartitionKey, exceptions


COSMOS_ENDPOINT = os.environ['AZURE_COSMOS_ENDPOINT']
COSMOS_KEY = os.environ['AZURE_COSMOS_KEY']

client = CosmosClient(COSMOS_ENDPOINT, COSMOS_KEY)
database = client.get_database_client('Technician AI')


def rate_message(user_id: str, conversation_id: str, message_id: str, rating: str, vehicle: str):
    """
    Rate a specific message within a conversation.
    """
    try:
        timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
        container = database.get_container_client('MessageRatings')

        conversation = {
            'id': user_id,
            'bike_model': vehicle,
            'conversation_id': conversation_id,
            'message_id': message_id,
            'rating': rating,
            'timestamp': timestamp,
            'partition_key': f"{conversation_id}|{message_id}"
        }

        # Upsert the updated conversation back to the database
        container.upsert_item(conversation)
        print(f"Message with ID {message_id} in conversation {conversation_id} has been rated {rating}.")

    except exceptions.CosmosHttpResponseError as e:
        print(f"Cosmos DB error occurred: {e.message}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")


def save_conversation_history(user_id:str, conversation_id: str, conversation_history: list, vehicle: str, status: str='active', feedback: dict={}):
    """
    Save the entire conversation history, overwriting the previous history.
    The conversation is stored with a unique conversation_id.
    """
    try:
        # Capture the timestamp for when the message is being saved
        timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
        
        # Get the container based on the vehicle
        container = database.get_container_client('ConversationHistory')
        
        # Create the conversation document
        conversation = {
            'id': user_id,
            'bike_model': vehicle,
            'conversation_id': conversation_id,
            'conversation_history': conversation_history,
            'status': status,
            'feedback': feedback,
            'timestamp': timestamp
        }
        
        # Upsert the full conversation (this replaces any existing conversation with the same ID)
        container.upsert_item(conversation)
        print(f"Conversation with ID {conversation_id} has been saved/overwritten.")

    except exceptions.CosmosHttpResponseError as e:
        # Catch Cosmos DB-specific errors
        print(f"Cosmos DB error occurred: {e.message}")
    except ValueError as e:
        # Catch errors related to invalid vehicle key in the mapper
        print(f"ValueError: {e}")
    except Exception as e:
        # Catch any other unexpected errors
        print(f"An unexpected error occurred: {e}")



def get_conversation_history(user_id: str, conversation_id: str, vehicle: str):
    """
    Retrieve a conversation using both id (the document ID) 
    and conversation_id (the partition key).
    """
    try:
        container = database.get_container_client("ConversationHistory")

        # Read using BOTH id and partition key
        item = container.read_item(
            item=user_id,
            partition_key=conversation_id
        )

        return item

    except exceptions.CosmosResourceNotFoundError:
        print(f"No item found with id={user_id} and conversation_id={conversation_id}")
        return None

    except Exception as e:
        print("Unexpected error:", e)
        return None


def get_conversation_ids_by_user(user_id: str, vehicle: str):
    """
    Retrieve all conversation IDs and their status associated with a specific user_id.
    """
    try:
        # Get the container for the specific vehicle
        container = database.get_container_client("ConversationHistory")
        
        # Cosmos DB query to find all conversation IDs and their status where user_id is in the conversation history
        query = """
        SELECT c.conversation_id, c.status
        FROM c
        WHERE c.id = @user_id
        """
        
        # Run the query with the provided user_id
        parameters = [{"name": "@user_id", "value": user_id}]
        
        # Query the container with cross-partition query enabled
        conversations = list(container.query_items(
            query=query,
            parameters=parameters,
            enable_cross_partition_query=True
        ))
        if not conversations:
            print(f"No conversations found for user_id: {user_id}")
            return []
        
        # Return the list of conversation_ids and their status
        return conversations

    except exceptions.CosmosResourceNotFoundError:
        print(f"No conversations found for user_id: {user_id}")
        return []
    except Exception as e:
        print(f"Unexpected error: {e}")
        return []
