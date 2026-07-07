from google import genai
from duckduckgo_search import DDGS
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=api_key) if api_key else genai.Client()
ddgs = DDGS()


def get_completion(prompt: str):
    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=prompt,
    )
    return response.text

def _format_results(results):
    formatted_items = []
    for result in results:
        title = result.get("title", "Untitled")
        url = result.get("url", "")
        body = result.get("body", "")
        formatted_items.append(f"- Title: {title}\n  URL: {url}\n  Snippet: {body}")
    return "\n".join(formatted_items)


def research_agent(query):
    try:
        all_results = []
        max_rounds = 3
        current_query = query

        for round_index in range(max_rounds):
            results = ddgs.text(current_query, max_results=5)
            if not results:
                break

            all_results.extend(results)
            critic_summary = critic_agent(all_results)

            judge_prompt = (
                f"Original question: {query}\n\n"
                f"All search results gathered so far:\n{_format_results(all_results)}\n\n"
                f"Critic's evaluation of the results:\n{critic_summary}\n\n"
                "State ENOUGH if you have enough information to answer the query. "
                "Otherwise, state NEED MORE INFORMATION."
            )
            decision = get_completion(judge_prompt).strip()
            print(f"Round {round_index + 1} decision: {decision}")

            if "NEED MORE INFORMATION" not in decision.upper():
                break

            reformulate_prompt = (
                f"Original question: {query}\n\n"
                f"All search results gathered so far:\n{_format_results(all_results)}\n\n"
                f"Critic's evaluation of the results:\n{critic_summary}\n\n"
                "Based on what's missing, write ONE specific search query "
                "that would help fill the gap. Respond with only the query text, nothing else."
            )
            current_query = get_completion(reformulate_prompt).strip() or current_query

        return all_results
    except Exception as e:
        print(f"Error searching internet: {e}")
        return []


def critic_agent(raw_results):
    critic_prompt = (
        "You are a critic agent that evaluates the relevance and quality of search results. "
        "Given the following raw search results, identify the most relevant information that directly answers the original query. "
        "If there are conflicting pieces of information, or there is not enough information to answer the query, please indicate that as well. "
        "Provide a summary of the key points and any conflicting information found in the results.\n\n"
        f"Raw search results:\n{_format_results(raw_results)}\n\n"
        "Please provide a concise summary of the most relevant information."
    )
    return get_completion(critic_prompt)


def writer_agent(filtered_results, critic_summary=None):
    writer_prompt = (
        "You are a writer agent that takes in filtered search results and generates a coherent report or answer to the original query. "
        "Using the following filtered search results, write a well-structured and informative response that directly addresses the original question. "
        "Ensure that the response is clear, concise, and provides a comprehensive answer based on the information available.\n\n"
        f"Evidence:\n{_format_results(filtered_results)}\n\n"
        f"Critic synthesis:\n{critic_summary or 'No critic summary provided.'}\n\n"
        "Please provide a well-structured and informative response with clear sourcing."
    )
    return get_completion(writer_prompt)


def combined_response(query):
    research_results = research_agent(query)
    critic_summary = critic_agent(research_results)
    writer_results = writer_agent(research_results, critic_summary)
    return writer_results


if __name__ == "__main__":
    print(combined_response("What are the main differences between how the European Union and the United States regulate AI, and which approach has more companies criticized?"))