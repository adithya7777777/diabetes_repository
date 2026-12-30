
from nlp.document_reterival import retrieve_information

print("DIABETES NLP CHATBOT")
print("--------------------")
print("Ask me anything about diabetes.")
print("Type 'exit' to stop.")

while True:

    question = input("\nYou: ").strip()

    if question.lower() == "exit":
        print("\nChatbot: Goodbye!")
        break

    if not question:
        print("\nChatbot: Please enter a question.")
        continue

    result = retrieve_information(question)

    if result:
        print("\nChatbot:", result["content"])

    else:
        print("\nChatbot: Sorry, I couldn't find relevant information.")
