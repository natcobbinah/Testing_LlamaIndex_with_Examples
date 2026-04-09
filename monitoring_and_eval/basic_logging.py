import logging 

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def retrieve_response(query):
    logger.info(f"Processing query: {query}")
    response = "This is a sample response"
    logger.info(f"Generated response: {response}")
    return response 

response = retrieve_response("What is LlamaIndex?")
print(response)