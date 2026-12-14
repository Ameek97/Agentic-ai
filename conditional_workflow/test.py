from dotenv import load_dotenv


from langchain_google_genai import ChatGoogleGenerativeAI
load_dotenv()


llm = ChatGoogleGenerativeAI(
                                  model="gemini-3.8-flash",
                                  max_tokens=None,
                                  timeout=None,
                                  max_retries=2,)

response = llm.invoke("Tell me about yourself")




print(response)
print("and now the other")

print(response.content)