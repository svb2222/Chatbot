#from langchain_community.chains import RetrievalQA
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
#rom sentence_transformers import SentenceTransformer
#too much chunk overlap, duplciates in dattaprocessing.py
embeddings_model=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

#is it okay that we are recreating the vector_store?
vector_store= Chroma(
    collection_name='Nashua_School_District_Database',
    embedding_function=embeddings_model,
    persist_directory='db'
)
retriever = vector_store.as_retriever()

#preTrainedModel = SentenceTransformer("all-MiniLM-L6-v2")
#preTrainedTokenizer =

llm_pipeline=pipeline(
    "text-generation",
    model="HuggingFaceTB/SmolLM2-360M-Instruct", #distilgpt2
    tokenizer="HuggingFaceTB/SmolLM2-360M-Instruct", #PreTrainedTokenizer
    max_new_tokens=120, #limits the lngth fo the egenrated output
    temperature=0.2, #scales probability distributionf or next word (makes it flatetr)
    top_p=0.9, #determiens porabbiltiy cutiff for token selection: we consider a braoder set of potnential enxt words?
    do_sample=True, #required for top_p. do_sample being True  itnroduces elemnt of rnadomeness vs greedy decoding where it takes hte token with the higehst [robability.]
    repetition_penalty=1.15, #doesn't storngly discourage token reuse
    return_full_text=True,
    pad_token_id=0 #in batch processing, fills the shorter sequences in a bacth so all sequences have the same length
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
#add parameters to pipeline in preprocessing script?

query=input("What's your question?")

document_chain=create_stuff_documents_chain(llm, langchain_prompt)
response = document_chain.invoke({"input": query, "context": retriever.invoke(query)})
print(response)
