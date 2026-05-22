# At first we need to call all the libraries and module we need

import os
import chromadb  #vector database
from dotenv import load_dotenv # load_dotenv helps to read the file dotenv
from chromadb.utils import embedding_functions   
from openai import  OpenAI  #### calling OpenAi for connecting to LLM of any model

load_dotenv()  # loading all the environment variables
open_apikey= os.getenv("OPEN_AI_KEY")
# embedding_function inside chromadb.utils and OpenAIEmbeddingFunction insde embedding_function...OpenAIEmbeddingFunction work like a middle man that links with Openai server 

open_ef= embedding_functions.OpenAIEmbeddingFunction( api_key=open_apikey, model_name= "name of that moidel")

# initializing chromadb client
chroma_client= chromadb.PersistentClient( path= " path name") # a function called persistent client inside chromadb object that returns a object which contains get or create function and also create folder in path
collection_name= " document"
collection= chroma_client.get_or_create_collection( name= collection_name, embedding_function= open_ef)# a function inside persistent client class that opens a database inside folder and returns object that contains add, query etc etc functions and stored in collection 
client= OpenAI(api_key=open_apikey)

def load_documents(directory_path):# function to load documents serially
    documents=[] 
    for i, filename in enumerate( os.listdir(directory_path)):
        if filename.endswith (".txt"):
         with open(os.path.join(directory_path, filename), "r", encoding= "utf-8") as file:
             documents.append({"id":f" doc{i}", "text": file.read()})
    return documents
             
def split_text(text)  :   
    start=0
    chunk_size=1000
    chunk=[]
    overlapping= 20 # similar words in every chunk so that no word is lost
    while( start<len(text)):
        end= start+ chunk_size
        chunk.append(text[start:end])
        start= end-overlapping
    return chunk
directory_path= " name of the folder"   
documents= load_documents(directory_path) # documents is a list of dictionaries havin keys id and text
 #splitting the text
chunked_documents=[]
for doc in documents:
    chunks=split_text(doc["text"])
    for i, chunk in enumerate(chunks):
        chunked_documents.append({"id":f" {doc['id']}_{i+1}","text":chunk})


def get_openai_embedding(text):
    response= client.embeddings.create(input= text, model= 'model name ')
    embedding= response.data[0].embedding
    return embedding


for doc in chunked_documents:
    doc["embedding"]= get_openai_embedding( doc["text"])


for doc in chunked_documents:
    collection.upsert( ids=[doc["id"]], documents=[doc["text"]], embeddings=[doc["embedding"]])


def query_documents( question, n_results= 2):
    result= collection.query( question, n_results)
    relevant_chunks= [doc for sublist in result["documents"] for doc in sublist]
    return relevant_chunks


def generate_response(relevant_chunks, question):
    context="\n\n". join( relevant_chunks)
    prompt= ( " u are an assistant"+ "\n\n  Qustion:\n" + question + "\n\n Relevant_documents:\n" + context)
    response= client.chat.completions.create( model= "gpt-3.5-turbo", messages= [ { "role": "system", "content": prompt}, { "role": "user", "content": question}])
    answer= response.choices[0].message.content
    return answer


 
 




        
    
  
 
        
        
           
       
             
