from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader
from langchain.document_loaders.pdf import PyPDFDirectoryLoader
from langchain.vectorstores import Chroma
from langchain.embeddings import GPT4AllEmbeddings
from operator import itemgetter
from os import listdir
from os.path import isfile, join 

import os

DATA_PATH="data/"
DB_PATH = "vectorstores/db/"

def create_vector_db():
#     loader = PyPDFDirectoryLoader(DATA_PATH)
#     documents = loader.load()
#     print(f"Processed {len(documents)} pdf files")
#     text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=50)
#     texts=text_splitter.split_documents(documents)
#     vectorstore = Chroma.from_documents(documents=texts, embedding=GPT4AllEmbeddings(),persist_directory=DB_PATH)      
#     vectorstore.persist()
    onlyfiles = [f for f in listdir(DATA_PATH) if isfile(join(DATA_PATH, f))]

    # #Filters the files which are in the html format
    onlyfiles = [x for x in onlyfiles]

    data = {}

    i = 0
    for file in onlyfiles:
        loader = PyPDFLoader('data/' + file)
        data[i] = loader.load()
        i+=1

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=25)
    #A dictionary which contains all the post split docs.
    texts = {}
    for i in range(len(data)):
    #the key of texts dictionary is the title of each file
        texts[data[i][0].metadata['source']] = text_splitter.split_documents(data[i])


    # Assuming 'texts' is a dictionary
    texts_keys = list(texts.keys())

    for i in range(len(texts)):
        vectordb = Chroma.from_documents(
            #takes in a list of documents
            texts[texts_keys[i]],
            #Embedding function, we are using OpenAI default
            embedding=GPT4AllEmbeddings(),
            #Specify the directory where you want these
            persist_directory=DB_PATH
        )
        #pushes these into the directory
        vectordb.persist()

if __name__=="__main__":
    create_vector_db()