#Block 1 — See the pipe operator create a RunnableSequence

from src.utils.llm import get_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

llm = get_llm("ollama")

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a gaming analyst."),
    ("human", "In one sentence, what is the main complaint about {game}?")
])

parser = StrOutputParser()

#Block 1 — See the pipe operator create a RunnableSequence

def runnable_sequence():
    chain = prompt | llm | parser
    print(type(chain))
    print(chain)
    result = chain.invoke({"game": "Marvel Rivals"})
    print(type(result))
    print(result)

#runnable_sequence()

#Block 2 — Streaming

def streaming():
    chain = prompt | llm | parser
    print("Streaming response:")
    for chunk in chain.stream({"game": "Valorant"}):
        print(chunk, end = "", flush = True)
    print()

#streaming()

#Block 3 — Batch processing

def batch_processing():
    games = [
        {"game": "Marvel Rivals"},
        {"game": "Valorant"},
        {"game": "Overwatch 2"},
        {"game": "Apex Legends"}
    ]
    chain = prompt | llm | parser
    results = chain.batch(games)
    for game, result in zip(games, results):
        print(f"{game['game']}: {result}")

#batch_processing()

#Block 4 — RunnableParallel

from langchain_core.runnables import RunnableParallel

def runnable_parallel():
    sentiment_prompt = ChatPromptTemplate([
        ("system", "You are a sentiment analyst. Reply in one word only: positive, negative, or mixed."),
        ("human", "What is the overall sentiment of {game} players right now?")
    ])
    issue_prompt = ChatPromptTemplate([
        ("system", "You are a gaming analyst. Reply in one sentence only."),
        ("human", "What is the top issue {game} players complain about?")
    ])
    parallel_chain = RunnableParallel({
        "sentiment": sentiment_prompt | llm | parser,
        "issue": issue_prompt | llm | parser
    })
    result = parallel_chain.invoke({"game": "Valorant"})
    print(result)

runnable_parallel()