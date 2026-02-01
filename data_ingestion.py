from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader  # Or other loaders (PDF, Web, etc.)
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# 1. Setup Embeddings (Same as before)
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

# 2. Load Your Documents
# You can use various loaders: TextLoader, PyPDFLoader, DirectoryLoader, WebBaseLoader, etc.
loader = TextLoader("my_facts.txt")  # 📂 Load from a file
documents = loader.load()

# 3. Split Documents into Chunks
# This is crucial for effective retrieval. Large documents are split into smaller, meaningful pieces.
text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=0)
chunks = text_splitter.split_documents(documents)

# 4. Create Vector Store and Persist to Disk
# This line does the core work: it generates embeddings for all chunks and stores them in ChromaDB.
# The `persist_directory` tells Chroma to save the index to the `./my_db` folder.
db = Chroma.from_documents(
    documents=chunks,          # The list of document chunks
    embedding=embeddings,      # The embedding model
    persist_directory="./my_db", # Directory to save the database
    collection_name="my_facts"   # Name of the collection within Chroma
)

print(f"Ingestion complete! {len(chunks)} chunks stored in './my_db'.")