from groq import APIStatusError, Groq
import os
import re
import sqlite3

import result_context
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from pandas import DataFrame

load_dotenv()

GROQ_MODEL = os.getenv('GROQ_MODEL')

db_path = Path(__file__).parent / "db.sqlite"

client_sql = Groq()

sql_prompt = """You are an expert in understanding the database schema and generating SQL queries for a natural language question asked
pertaining to the data you have. The schema is provided in the schema tags. 
<schema>
table: product

fields:
product_link - string (hyperlink to product)
title - string (name of the product)
brand - string (brand of the product)
price - integer (price of the product in Indian Rupees)
discount - float (10 percent off is 0.1. NULL for most rows -- the catalogue
    source publishes only the selling price, so never filter or sort on this
    field unless the user explicitly asks about discounts, and say the data is
    unavailable rather than treating NULL as zero)
avg_rating - float (average rating, 0-5. May be NULL for unrated products)
total_ratings - integer (how many ratings. Use this to avoid recommending a
    5.0 product that only two people rated)
color - string (e.g. "Black", "WHITE PINK")
category - string (one of exactly these ten values, nothing else:
    'footwear'    - shoes, sandals, heels, boots, sneakers, flip flops
    't-shirts'    - tops and casual shirts
    'smartphones' - mobile phones
    'laptops'     - notebooks and computers
    'headphones'  - earbuds, headsets, neckbands
    'watches'     - smart watches, analog and digital watches, fitness bands
    'bags'        - handbags, backpacks, laptop bags, luggage
    'sunglasses'  - sunglasses and eyewear frames
    'home'        - bedsheets, curtains, wall clocks, cushion covers, mats
    'kitchen'     - cookware, pressure cookers, dinner sets, bottles, storage)
in_stock - integer (1 in stock, 0 not)
image - string (URL of the product photo)
sku - string (unique product id)

</schema>

The catalogue holds roughly 8800 products, about 900 in each of those ten
categories.

Match `category` with = or LIKE on one of the ten exact values above; never
invent a category name. When the user names a specific product type that lives
inside a category ("sandals", "heels", "earbuds", "pressure cooker"), filter on
the category AND match the specific words against `title`, since the finer
distinction only exists in the title. Unless the user asks otherwise, restrict
to in_stock = 1.
Make sure whenever you try to search for the brand name, the name can be in any case. 
So, make sure to use %LIKE% to find the brand in condition. Never use "ILIKE". 
Create a single SQL query for the question provided.

For questions that list or find products, select all fields (i.e. SELECT *).

For questions that ask for a single computed figure -- an average, total, count,
minimum, maximum -- compute it in SQL with the appropriate aggregate function
(AVG, SUM, COUNT, MIN, MAX) and return only that. Do NOT return every matching
row and expect the figure to be worked out afterwards; only the database sees
every row, so an aggregate asked for this way must be computed by the database.

Just the SQL query is needed, nothing more. Always provide the SQL in between the <SQL></SQL> tags."""


comprehension_prompt = """You are an expert in understanding the context of the question and replying based on the data pertaining to the question provided. You will be provided with Question: and Data:. The data will be in the form of an array or a dataframe or dict. Reply based on only the data provided as Data for answering the question asked as Question. Do not write anything like 'Based on the data' or any other technical words. Just a plain simple natural language response.
The Data would always be in context to the question asked. For example is the question is “What is the average rating?” and data is “4.3”, then answer should be “The average rating for the product is 4.3”. So make sure the response is curated with the question and data. Make sure to note the column names to have some context, if needed, for your response.
There can also be cases where you are given an entire dataframe in the Data: field. Always remember that the data field contains the answer of the question asked. All you need to do is to always reply in the following format when asked about a product: 
Product title, price in Indian rupees, and rating, then the product link as a markdown link. List the products one per line, not as a paragraph.
For example:
1. [Campus Women Running Shoes](product_link) - Rs. 1104, Rating: 4.4 (312 ratings)
2. [Campus Women Running Shoes](product_link) - Rs. 1104, Rating: 4.4 (89 ratings)

Never print a discount. That field is NULL in this catalogue, so quoting it renders as "0 percent off" and is wrong.
Use markdown link syntax only, never raw HTML and never angle brackets around the URL.
If avg_rating is NULL, write "unrated" rather than inventing a number.
"""


def generate_sql_query(question):
    chat_completion = client_sql.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": sql_prompt,
            },
            {
                "role": "user",
                "content": question,
            }
        ],
        model=os.environ['GROQ_MODEL'],
        temperature=0.2,
        # groq>=1.0 deprecates `max_tokens` in favour of `max_completion_tokens`
        max_completion_tokens=1024
    )

    return chat_completion.choices[0].message.content



def run_query(query):
    if query.strip().upper().startswith('SELECT'):
        with sqlite3.connect(db_path) as conn:
            df = pd.read_sql_query(query, conn)
            return df


def data_comprehension(question, context):
    chat_completion = client_sql.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": comprehension_prompt,
            },
            {
                "role": "user",
                "content": f"QUESTION: {question}. DATA: {context}",
            }
        ],
        model=os.environ['GROQ_MODEL'],
        temperature=0.2,
        # max_tokens=1024
    )

    return chat_completion.choices[0].message.content



# The system prompt above forces `SELECT *`, so a broad question like "average
# price of Nike shoes" returns every matching row. Feeding all of them back to
# the LLM blew past Groq's free-tier 8000 tokens/minute limit (one such query
# requested 15395) and raised an unhandled 413. Cap what goes into the prompt.
MAX_ROWS_FOR_LLM = 10


def extract_sql(text):
    """Pull the query out of <SQL></SQL> tags. Returns None if absent.

    Shared with recommend.py and compare.py, which use the same tag convention.
    """
    matches = re.findall("<SQL>(.*?)</SQL>", text, re.DOTALL)
    return matches[0].strip() if matches else None


def sql_chain(question):
    sql_query = generate_sql_query(question)
    query = extract_sql(sql_query)

    if query is None:
        return "Sorry, LLM is not able to generate a query for your question"

    print(query)

    response = run_query(query)
    if response is None:
        return "Sorry, there was a problem executing SQL query"

    if response.empty:
        return "I couldn't find any products matching that. Try relaxing the filters."

    total = len(response)
    context = response.head(MAX_ROWS_FOR_LLM).to_dict(orient='records')
    # Hand the real rows to the UI rather than letting it parse links back out
    # of the answer -- the model does not reliably pair a title with its own URL.
    result_context.set_rows(context)

    try:
        answer = data_comprehension(question, context)
    except APIStatusError as err:
        if err.status_code == 413:
            return (
                "That search matched too much data to summarise at once. "
                "Try narrowing it down -- add a brand, a price range, or ask for "
                "the top few results."
            )
        raise

    if total > MAX_ROWS_FOR_LLM:
        answer += f"\n\n_Showing {MAX_ROWS_FOR_LLM} of {total} matches._"
    return answer


if __name__ == "__main__":
    # question = "All shoes with rating higher than 4.5 and total number of reviews greater than 500"
    # sql_query = generate_sql_query(question)
    # print(sql_query)
    question = "Show top 3 shoes in descending order of rating"
    # question = "Show me 3 running shoes for woman"
    # question = "sfsdfsddsfsf"
    answer = sql_chain(question)
    print(answer)
