#Block 1 — raw LLM call, no LangChain abstractions

from src.utils.llm import get_llm
from dotenv import load_dotenv

load_dotenv()

def raw_call():
    llm = get_llm("ollama")
    response = llm.invoke("What makes a game community toxic?")
    print(type(response))
    print(response.content)
    print(response.response_metadata)

#raw_call()

#Block 2 — prompt template, no LangChain abstractions
from langchain_core.prompts import ChatPromptTemplate

def template_call():
    llm = get_llm("ollama")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert gaming community analyst. Be concise and specific."),
        ("human", "Analyze the main complaints players have about {game} based on your knowledge.")
    ])

    formatted = prompt.invoke({"game": "Marvel Rivals"})
    print(formatted)
    
    response = llm.invoke(formatted)
    print(response.content)

#template_call()

#Block 3 — add an output parser

from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

def parse_call():
    llm = get_llm("ollama")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a gaming community analyst. Always respond in valid JSON only."),
        ("human", """Analyze player sentiment for {game}. 
        Return a JSON object with these exact keys:
        - overall_sentiment: string (positive/negative/mixed)
        - top_complaint: string
        - top_praise: string
        - community_health_score: integer 1-10""")
    ])
    
    str_parser = StrOutputParser()
    json_parser = JsonOutputParser()

    formatted = prompt.invoke({"game": "Valorant"})
    raw_response = llm.invoke(formatted)
    as_string = str_parser.invoke(raw_response)
    as_dict = json_parser.invoke(raw_response)

    print("As String: ", as_string)
    print("As Dict: ", as_dict)
    print("Top_Complaint: ", as_dict.get("top_complaint"))

#parse_call()

#Block 4 — combine them with the pipe operator

def chain_call():
    llm = get_llm("ollama")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a gaming community analyst. Always respond in valid JSON only."),
        ("human", """Analyze player sentiment for {game}.
        Return a JSON object with these exact keys:
        - overall_sentiment: string (positive/negative/mixed)
        - top_complaint: string  
        - top_praise: string
        - community_health_score: integer 1-10""")
    ])

    json_parser = JsonOutputParser()

    chain = prompt | llm | json_parser
    result = chain.invoke({"game": "Marvel Rivals"})

    print(type(result))
    print(result)
    print("-------------------------------"*10)
    result2 = chain.invoke({"game": "Valorant"})
    print(type(result2))
    print(result2)

chain_call()