from transformers import pipeline
from transformers import PreTrainedModel
from transformers import PreTrainedTokenizer
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
embeddings_model=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vector_store= Chroma(
    collection_name='Nashua_School_District_Database',
    embedding_function=embeddings_model,
    persist_directory='db'
)
retriever = vector_store.as_retriever()


llm_pipeline=pipeline(
    "text-generation",
    model="HuggingFaceTB/SmolLM2-360M-Instruct", 
    tokenizer="HuggingFaceTB/SmolLM2-360M-Instruct", 
    max_new_tokens=120, 
    temperature=0.2, 
    top_p=0.9,
    do_sample=True, 
    repetition_penalty=1.15,
    return_full_text=True,
    pad_token_id=0 
)
llm=HuggingFacePipeline(pipeline=llm_pipeline)

langchain_prompt = PromptTemplate.from_template(
    """Use the given context to answer the question. If you don't know the
    answer, say you don't know. Use 3 sentences maximum and keep the answer
    concise.
    Context: {context}
    Question: {input}
    Answer: """
)

query=input("What's your question?")

document_chain=create_stuff_documents_chain(llm, langchain_prompt)
response = document_chain.invoke({"input": query, "context": retriever.invoke(query)})
print(response)
