from agents import build_reader_agent, build_search_agent, writer_chain, critic_chain
from langchain_core.messages import ToolMessage

def run_research_pipeline(topic: str)-> dict:
    state={}

    #serch agent is working
    print("\n"+"="*50)
    print("step1-- search agent is working---")
    print("="*50)

    search_agent= build_search_agent()
    search_result=search_agent.invoke({
        "messages":[("user",f"find recent, reliable and detailed information about {topic}")]
    })
    tool_output = ""

    for message in search_result["messages"]:
        if isinstance(message, ToolMessage):
            tool_output = message.content

    state["search_result"] = tool_output
    print("\nsearch result", state['search_result'])


    #reader agent
    print("\n"+"="*50)
    print("step2-- reader agent extracting top resources---")
    print("="*50)

    reader_agent= build_reader_agent()
    reader_result=reader_agent.invoke({
         "messages": [("user",
            f"Based on the following search results about '{topic}', "
            f"pick the most relevant URL and scrape it for deeper content.\n\n"
            f"Search Results:\n{state['search_result'][:800]}"
        )]
    })
    tool_output = ""

    for message in reader_result["messages"]:
        if isinstance(message, ToolMessage):
            tool_output = message.content

    state["scrapped_result"] = tool_output

    print("\nscrapped content", state['scrapped_result'])



    #writer chain
    print("\n"+"="*50)
    print("step3-- writer drafting the report---")
    print("="*50)
    combined_research=(
        f"SEARCH RESULTS: \n{state['search_result']}\n\n"
        f"SCRAPPED RESULT:\n{state['scrapped_result']}"
    )

    state['report']= writer_chain.invoke({
        "topic": topic,
        "research": combined_research
    })
    print("\n final report", state['report'])


    #critic report 
    print("\n"+"="*50)
    print("step4-- critic reviewing the report ---")
    print("="*50)

    state['feedback']= critic_chain.invoke({
        "report": state['report']
    })

    print("\n critic report", state['feedback'])






if __name__=="__main__":
    topic=input("enter your research topic:- ")
    run_research_pipeline(topic)

    
