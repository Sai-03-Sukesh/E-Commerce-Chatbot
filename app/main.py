"""Streamlit entry point for the e-commerce chatbot.

Routes each message to one of six intent handlers, and additionally supports
visual search: upload a photo and the app finds catalogue products that look
like it.
"""

from pathlib import Path

import streamlit as st

import product_cards
import result_context
from compare import compare_chain
from faq import ingest_faq_data, faq_chain
from product_qa import product_qa_chain
from recommend import recommend
from router import router
from smalltalk import talk
from sql import sql_chain

faqs_path = Path(__file__).parent / "resources" / "faq_data.csv"
ingest_faq_data(faqs_path)

FALLBACK_REPLY = (
    "Sorry, I didn't quite catch that. I can help with store policies "
    "(returns, refunds, payment), search the catalogue (\"Nike shoes under "
    "Rs. 3000\"), compare brands, recommend something for an activity, or tell "
    "you what reviewers say about a product."
)

HANDLERS = {
    'faq': faq_chain,
    'sql': sql_chain,
    'small-talk': talk,
    'product-qa': product_qa_chain,
    'compare': compare_chain,
    'recommend': recommend,
}


def ask(query):
    # Drop anything a previous turn left behind before the handler runs.
    result_context.clear()
    route = router(query).name
    handler = HANDLERS.get(route)
    if handler is None:
        # router returns name=None when nothing clears the score threshold
        return FALLBACK_REPLY
    return handler(query)


st.set_page_config(page_title="E-commerce Bot", page_icon="🛍️")
st.title("E-commerce Bot")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.subheader("Visual search")
    st.caption("Upload a product photo to find similar items.")
    uploaded = st.file_uploader("Product photo", type=["png", "jpg", "jpeg", "webp"])

    st.divider()
    st.caption(
        "**8,765 products across 10 categories**\n\n"
        "footwear · t-shirts · smartphones · laptops · headphones · "
        "watches · bags · sunglasses · home · kitchen"
    )
    st.caption(
        "**Try asking**\n\n"
        "- How long do I have to return something?\n"
        "- Show me 3 laptops under 50000\n"
        "- What should I buy for college?\n"
        "- Samsung vs realme\n"
        "- Is the battery good according to buyers?"
    )

if "messages" not in st.session_state:
    st.session_state["messages"] = []

def render_product_cards(products):
    """Thumbnail strip for the products an answer mentioned."""
    if not products:
        return
    for column, product in zip(st.columns(len(products)), products):
        with column:
            try:
                st.image(product["image"], use_container_width=True)
            except Exception:
                # A dead image URL should not take the whole answer down.
                pass
            st.caption(product_cards.caption(product))


for message in st.session_state.messages:
    with st.chat_message(message['role']):
        if message.get('image') is not None:
            st.image(message['image'], width=200)
        st.markdown(message['content'])
        render_product_cards(message.get('products'))

# ------------------------------------------------------------ image search
# Guarded so re-running the script (Streamlit reruns on every interaction)
# does not re-search the same upload on each rerun.
if uploaded is not None and st.session_state.get("last_upload") != uploaded.name:
    st.session_state["last_upload"] = uploaded.name

    from PIL import Image
    import image_search

    image = Image.open(uploaded).convert("RGB")
    with st.chat_message("user"):
        st.image(image, width=200)
        st.markdown("_Find products like this_")
    st.session_state.messages.append(
        {"role": "user", "content": "_Find products like this_", "image": image})

    matches = []
    if image_search.available() == 0:
        reply = ("Visual search isn't set up yet. Run `python app/build_vectors.py` "
                 "to index product images first.")
    else:
        with st.spinner("Looking for similar products..."):
            hits = image_search.search_by_image(image)
            reply = image_search.format_hits(hits)
            # The image index carries its own photo URLs, so no DB lookup needed.
            matches = [
                {"image": h.get("image"), "title": h.get("title"),
                 "price": h.get("price"), "rating": h.get("rating")}
                for h in hits if h.get("image")
            ]

    with st.chat_message("assistant"):
        st.markdown(reply)
        render_product_cards(matches)
    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "products": matches})

# -------------------------------------------------------------- text chat
query = st.chat_input("Write your query")

if query:
    with st.chat_message("user"):
        st.markdown(query)
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = ask(query)
        st.markdown(response)
        # Prefer the rows the agent actually queried; fall back to parsing the
        # answer only for agents that do not report them.
        products = product_cards.from_rows(result_context.take_rows(), response)
        if not products:
            products = product_cards.extract_products(response)
        render_product_cards(products)
    st.session_state.messages.append(
        {"role": "assistant", "content": response, "products": products})
