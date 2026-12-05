from langchain_text_splitters import CharacterTextSplitter
splitter = CharacterTextSplitter(chunk_size=10,chunk_overlap=1)
data = """What is Machine Learning? Machine Learning (ML) is a branch of
    Artificial Intelligence that enables computers to learn patterns
    from data and make predictions or decisions without being explicitly
    programmed for every task."""
chunks = splitter.split_documents(data)
print(len(chunks))