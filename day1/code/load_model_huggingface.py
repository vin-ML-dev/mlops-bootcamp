# json: lets us save data to a .json file
import json

# model_info: gets details about a model from Hugging Face (like its version ID)
from huggingface_hub import model_info
#Used to get information about a model, including its exact version ID (SHA).

# AutoTokenizer: converts text into numbers (tokens) the model understands
# AutoModelForCausalLM: loads a model that generates text, one token at a time
from transformers import AutoTokenizer, AutoModelForCausalLM
#AutoTokenizer: Converts normal text into numbers (tokens) 
#that the model understands
#-------
#AutoModelForCausalLM: Loads a language model that generates text.
#-------------
# The name of the model on Hugging Face (Base version)
model_name = "Qwen/Qwen3-1.7B-Base"
# Instruct version (remove the # to use it instead)
#model_name = "Qwen/Qwen3-1.7B"


# Download (first time only) and load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
#Downloads the tokenizer (if not already downloaded).
#Loads it into the variable tokenizer.
#It converts text into tokens that the AI understands.
#-----------
# Download (first time only) and load the model
model = AutoModelForCausalLM.from_pretrained(model_name)
#Downloads and loads the AI model.
#Stores the loaded model in the variable model.
#This model will generate answers to our questions.
#----------------
#after loading a model to put the model into evaluation mode (inference mode).
#It is not compulsory in every situation, but it is highly recommended 
#when we are using a trained model for predictions or inference.
model.eval()

#=======================
# Get the exact version ID of the model, so we know which version we used
revision = model_info(model_name).sha
#Gets information about the selected model from Hugging Face.
#.sha extracts its exact version ID.
#This helps us identify which version of the model we used.
#--------------

# A list of questions (prompts) to send to the model
prompts = [
    "What is MLOps?",
    "What is the capital of France?",
    "Write one sentence about Python.",
]

# An empty list to store each prompt and its response
results = []

# Repeat the steps below for each prompt
for prompt in prompts:
    # Convert the prompt text into tokens (numbers); "pt" means PyTorch format
    inputs = tokenizer(prompt, return_tensors="pt")
    #Converts the question into tokens (numbers).
    #return_tensors="pt" means the output will be in PyTorch tensor format.
    #Stores the converted question in inputs.
    #----------------------
    # Ask the model to generate up to 100 new tokens
    #The double asterisk (**) unpacks a dictionary into keyword arguments
    outputs = model.generate(**inputs, max_new_tokens=100)
    #Sends the question to the AI model.
    #The model generates an answer.
    #**inputs passes the tokenized input to the model.
    #max_new_tokens=100 means the model can generate up to 100 new tokens.
    #------------------
    # Convert the output tokens back into readable text, removing special tokens
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    #Converts the generated tokens back into readable text.
    #outputs[0] selects the generated output.
    #skip_special_tokens=True removes special tokens.
    #Stores the readable text in response.
    #------------------------
    # Show the prompt on the screen
    print("Prompt:", prompt)
    # Show the model's response on the screen
    print("Response:", response)
    # Print a line to separate each result
    print("-" * 40)

    # Add this prompt and response to the results list
    results.append({"prompt": prompt, "response": response})

# Open (or create) the file sample_responses.json in write mode
with open("sample_responses.json", "w") as f:
    # Save the model name, version ID, and all responses into the file
    # indent=2 makes the file easy to read
    json.dump({"model": model_name, "revision": revision, "responses": results}, f, indent=2)
#Saves all the collected information into the JSON file.
#It saves three things:

#    model: Name of the AI model.
#    revision: Exact version ID of the model.
#    responses: All questions and their answers.

#indent=2 makes the JSON file properly formatted and easy to read.
