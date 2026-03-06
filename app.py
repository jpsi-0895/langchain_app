import os
from langchain.llms import HuggingFaceHub
from langchain.chains import ConversationChain, RetrievalQA
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.agents import initialize_agent, Tool

# -------------------------------
# 1. LLM Setup (Hugging Face)
# -------------------------------
llm = HuggingFaceHub(
    repo_id="google/flan-t5-small",  # lightweight free model
    model_kwargs={"temperature": 0.7, "max_length": 200}
)

# -------------------------------
# 2. Chatbot
# -------------------------------
chatbot = ConversationChain(llm=llm, verbose=True)

def run_chatbot():
    print("=== Chatbot ===")
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        response = chatbot.run(user_input)
        print(f"Bot: {response}")

# -------------------------------
# 3. RAG System
# -------------------------------
# Load documents from docs/
doc_texts = []
doc_dir = "docs"
for file_name in os.listdir(doc_dir):
    if file_name.endswith(".txt"):
        with open(os.path.join(doc_dir, file_name), "r") as f:
            doc_texts.append(f.read())

# Create embeddings and vectorstore
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_texts(doc_texts, embeddings)
retriever = vectorstore.as_retriever()

# Create RAG chain
rag = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"
)

def run_rag():
    print("=== RAG System ===")
    while True:
        query = input("Question: ")
        if query.lower() in ["exit", "quit"]:
            break
        answer = rag.run(query)
        print(f"Answer: {answer}")

# -------------------------------
# 4. Agent (Calculator Tool)
# -------------------------------
tools = [
    Tool(
        name="Calculator",
        func=lambda x: str(eval(x)),
        description="Performs math calculations"
    )
]

agent = initialize_agent(tools, llm, agent="zero-shot-react-description", verbose=True)

def run_agent():
    print("=== Agent ===")
    while True:
        task = input("Task: ")
        if task.lower() in ["exit", "quit"]:
            break
        response = agent.run(task)
        print(f"Result: {response}")

# -------------------------------
# 5. Main Menu
# -------------------------------
def main():
    while True:
        print("\nSelect mode:")
        print("1. Chatbot")
        print("2. RAG")
        print("3. Agent")
        print("4. Exit")
        choice = input("Enter choice: ")
        if choice == "1":
            run_chatbot()
        elif choice == "2":
            run_rag()
        elif choice == "3":
            run_agent()
        elif choice == "4":
            break
        else:
            print("Invalid choice. Try again.")

if __name__ == "__main__":
    main()