from operator import itemgetter
from os import listdir
from os.path import isfile, join
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.llms import Ollama
from langchain.callbacks.manager import CallbackManager
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain.embeddings import GPT4AllEmbeddings
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate


DATA_PATH="data"
DB_PATH = "vectorstores/db/"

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