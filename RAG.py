#import required dependencies
from langchain_community.embeddings import GPT4AllEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.callbacks.manager import CallbackManager
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
import chainlit as cl
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.storage import InMemoryStore
from langchain.retrievers import ParentDocumentRetriever
from langchain.memory import ChatMessageHistory, ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain_community.document_loaders import PyPDFLoader
from os import listdir
from os.path import isfile, join
from chromadb.config import Settings

# Prompt Template
job_helper_prompt_template = """
You are an assistant for helping Chris Krieg with job applications. \
Use the following pieces of retrieved context to answer the question. \
    
Context: {context}
Job Description: {question} 

"""


cover_letter_prompt_template = """
You are an assistant for writing cover letters to companies. \
Use the following pieces of retrieved context to personalize the cover letter that highlights Chris Krieg's best qualities and previous experience. \
Please keep the cover letter concise to 250 words or less. \

Context: {context}
Job Description: {question}

Generated cover letter:
"""

resume_header_prompt_template = """
You are an assistant for writing resume summary. \
Use the following job description and pieces of retrieved context to tailor the resume summary to the job that Chris Krieg is applying to. \
Please keep the resume summary concise to 40 words or less. \

Context: {context}
Job Description: {question}

Generated resume summary:
"""

linkedin_about_prompt_template = """
You are an assistant for writing LinkedIn "About" sections. \
Use the following job titles and pieces of retrieved context to make Chris Krieg attractive to recruiters looking for potential candidates. \
Please keep the LinkedIn "About" section concise to 300 words or less. \

Context: {context}
Job titles: {question}

Generated LinkedIn "About" section:
"""

#load the LLM
def load_llm():
    llm = Ollama(
        model="chris-mistral",
        verbose=True,
        callback_manager=CallbackManager([StreamingStdOutCallbackHandler()]),
    )
    return llm
    
@cl.on_chat_start
async def start():
    '''
    Initializing documents and embeddings
    '''
    
    msg = cl.Message(content="Intializing vector db...")
    await msg.send()
    
    DATA_PATH="data"

    onlyfiles = [f for f in listdir(DATA_PATH) if isfile(join(DATA_PATH, f))]

    # #Filters the files which are in the html format
    onlyfiles = [x for x in onlyfiles]

    data = {}

    i = 0
    for file in onlyfiles:
        loader = PyPDFLoader('data/' + file)
        data[i] = loader.load()
        i+=1

    #Tells how to split the children
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=10)
    #Tells how to split the parent
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=50)
    vectorstore = Chroma(
        collection_name="full_documents", 
        embedding_function=GPT4AllEmbeddings(),
        client_settings=Settings(anonymized_telemetry=False)
    )
    #Creates a document store in memory
    store = InMemoryStore()
    #This retriever takes vector store and document store
    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter = parent_splitter
    )
    
    for i in range(len(data)):
        retriever.add_documents(data[i])
        
    
    '''
    Initializing chat history and memory
    '''
    message_history = ChatMessageHistory()

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        output_key="answer",
        chat_memory=message_history,
        return_messages=True,
    )
    
    combine_docs_prompt = PromptTemplate(template=job_helper_prompt_template,
        input_variables=['context', 'question'])
    
    # This controls how the standalone question is generated.
    # Should take `chat_history` and `question` as input variables.
    job_helper_template = (
        "Combine the chat history and follow up question into "
        "a standalone question. Chat History: {chat_history}"
        "Follow up question: {question}"
        "Then write a response that appropriately completes the request"
    )
    
    cover_letter_template = (
        "Combine the chat history and follow up question into "
        "a standalone question. Chat History: {chat_history}"
        "Follow up question: {question}"
        "Then modify the cover letter including the additional requests and retrieved context."
        "Please keep the cover letter concise to 250 words or less."
        "Generated cover letter: "
    )
    
    resume_summary_template = (
        "Combine the chat history and follow up question into "
        "a standalone question. Chat History: {chat_history}"
        "Follow up question: {question}"
        "Then modify the resume summary including the additional requests and retrieved context."
        "Please keep the resume summary concise to 40 words or less."
        "Generated resume summary: "
    )
    
    linkedin_about_template = (
        "Combine the chat history and follow up question into "
        "a standalone question. Chat History: {chat_history}"
        "Follow up question: {question}"
        "Then modify the LinkedIn 'About' section including the additional requests using the retrieved context."
        "Please keep the LinkedIn 'About' section concise to 300 words or less."
        "Generated LinkedIn 'About' section: "
    )
    question_prompt = PromptTemplate.from_template(job_helper_template)
    
    # Create a chain that uses the Chroma vector store
    chain = ConversationalRetrievalChain.from_llm(
        llm=load_llm(),
        retriever=retriever,
        condense_question_prompt=question_prompt,
        chain_type="stuff",
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": combine_docs_prompt}
    )
    
    # Let the user know that the system is ready    
    msg.content= "Hi, welcome to the cover letter generator. Lets begin by pasting the job description. "
    await msg.update()
    
    cl.user_session.set("chain", chain)


@cl.on_message
async def on_message(message: cl.Message):
    chain=cl.user_session.get("chain")
    cb = cl.AsyncLangchainCallbackHandler(
        stream_final_answer=True,
        answer_prefix_tokens=["FINAL", "ANSWER"]
    )
    cb.answer_reached=True
    await chain.acall(message.content, callbacks=[cb])