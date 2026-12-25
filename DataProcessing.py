from langchain_huggingface import HuggingFaceEmbeddings
#from sentence_transformers import SentenceTransformer
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

#random pretrained sentence transofmrer model
embeddings_model=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

#embeddings=embeddings_model.encode("hello")
#embedding2=embeddings_model.encode("goodbye")
#similarity=embeddings_model.similarity(embedding1, embedding2)
#print(similarity)

vector_store= Chroma( #prevent this form udpatign the vectore_store with teh same documents veyre time we run this file, maybe if it ahs the same file name, skip over
    collection_name='Nashua_School_District_Database',
    embedding_function=embeddings_model,
    persist_directory='db'
)
#storing vector store in 'db' folder

doc_loader = PyPDFDirectoryLoader(r"data") #retruns a list of Document objects
raw_docs = doc_loader.load()
#imported pdf files

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size= 300, #max numebr of charcaters allwoed ine ach chunk
    chunk_overlap= 200, #how many characters are restatted in new chunks from prior chunks to rpeserve context
    length_function= len, #built in len function that decides whta 300a nd 200 in chunk_size and chunk_poverlap represent
    is_separator_regex="\n" #split at the end of liens or pargraphs
)

chunks = text_splitter.split_documents(raw_docs)
#print(chunks[200])

vector_store.add_documents(documents=chunks)
#vectordb=Chroma.from_documents(documents=chunks, embedding=embeddings_model, persist_directory='db')
