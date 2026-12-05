
from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(
    chunk_size=10,
    chunk_overlap=1,
    separator=" "
)

data = """What is Machine Learning? Machine Learning (ML) is a branch of
Artificial Intelligence that enables computers to learn patterns
from data and make predictions or decisions without being explicitly
programmed for every task."""

chunks = splitter.split_text(data)

print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i+1}: {chunk}")
