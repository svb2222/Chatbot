from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

embeddings_model=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vector_store= Chroma( 
    collection_name='Nashua_School_District_Database',
    embedding_function=embeddings_model,
    persist_directory='db'
)

doc_loader = PyPDFDirectoryLoader(r"data") 
raw_docs = doc_loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size= 300, 
    chunk_overlap= 200, 
    length_function= len, 
    is_separator_regex="\n" 
)

chunks = text_splitter.split_documents(raw_docs)

vector_store.add_documents(documents=chunks)
