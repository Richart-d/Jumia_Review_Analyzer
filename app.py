import streamlit as st
import requests
from bs4 import BeautifulSoup
from openai import OpenAI
import pandas as pd
import json
import re
import time
import plotly.express as px


# ---------------- Streamlit Config ----------------
st.set_page_config(
    page_title="🛍️ Jumia Review Analyzer",
    layout="centered",
    page_icon="🛒"
)

# --- Global style polish (safe) ---
st.markdown("""
<style>
:root {
  --app-font: -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji", sans-serif;
}

/* Apply a clean, boldish typographic feel */
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
  font-family: var(--app-font) !important;
  font-size: 16px;
}

/* Headings */
h1, h2, h3 {
  font-family: var(--app-font) !important;
  font-weight: 800 !important;
  letter-spacing: -0.015em;
}

/* Make small text a tad clearer */
p, .stMarkdown, .stCaption {
  line-height: 1.5;
}

/* DataFrame readability */
[data-testid="stDataFrame"] {
  font-size: 0.95rem;
}

/* Sidebar labels */
[data-testid="stSidebar"] * {
  font-family: var(--app-font) !important;
}
</style>
""", unsafe_allow_html=True)


# # ---------------- Sidebar ----------------
st.sidebar.header("🔧 Configuration")
url = st.sidebar.text_input("🧾 Review Page URL", placeholder="https://www.jumia.com.ng/catalog/productratingsreviews/sku/...")
max_pages = st.sidebar.number_input("📄 Max Pages to Scrape", min_value=1, max_value=20, value=3)
submit = st.sidebar.button("🚀 Analyze Reviews")

# # ---------------- Header ----------------
col1, col2 = st.columns([1, 4])
with col1:
    st.image("https://i.imgur.com/zV6s4zP.png", width=80)  # Add your logo or remove this
with col2:
    st.markdown(
        "<h1 style='color:#FF6600; font-family:-apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif; "
        "font-weight:800; letter-spacing:-0.02em; margin-bottom:0.2rem;'>Jumia Sentiment Analyzer</h1>",
        unsafe_allow_html=True
    )
    st.caption("Scrape, Analyze, and Visualize Review Sentiments from Jumia with AI")


st.markdown("---")



# ---------------- API Setup ----------------
api_key = st.secrets["OPENROUTER_API_KEY"]
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

# ---------------- Functions ----------------
def scrape_reviews(base_url, max_pages=3):
    all_comments = []
    for page_num in range(1, max_pages + 1):
        url = f"{base_url}?page={page_num}"
        res = requests.get(url)
        if res.status_code != 200:
            break
        soup = BeautifulSoup(res.content, "html.parser")
        reviews = soup.find_all("article", class_="-pvs -hr _bet")
        if not reviews:
            break
        for review in reviews:
            try:
                h3 = review.find("h3", class_="-m -fs16 -pvs").text.strip()
                p = review.find("p", class_="-pvs").text.strip()
                comment = f"{h3} {p}"
                all_comments.append(comment)
            except:
                continue
        time.sleep(1.5)
    return all_comments

def classify_review(comment):
    prompt = f"""
    Classify the following eCommerce review into:
    1. Sentiment: Positive, Negative, or Neutral
    2. Tone: e.g., happy, angry, disappointed, excited, frustrated, etc.

    Review: \"{comment}\"

    Return format (JSON only):
    {{
      "sentiment": "...",
      "tone": "...",
      "comment": "{comment}"
    }}
    """
    try:
        response = client.chat.completions.create(
            model="mistralai/mistral-small-3.2-24b-instruct:free",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type":'json_object'}
        )
        reply = response.choices[0].message.content.strip()
        # print("RAW:", reply)  # Debug

        # More robust cleaning
        # cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", reply.strip(), flags=re.IGNORECASE | re.DOTALL)
        
        result = json.loads(reply)
        return result
    except Exception as e:
        print("Error:", e)
        return {"sentiment": "Error", "tone": "Error", "comment": comment}
    


# ---------------- Main Logic ----------------
if submit:
    if not url:
        st.warning("⚠️ Please provide a valid product review page URL.")
    else:
        with st.spinner("🔍 Scraping and analyzing..."):
            reviews = scrape_reviews(url, max_pages)
            if not reviews:
                st.warning("No reviews collected. Check your URL or try fewer pages.")
            else:
                results = []
                for review in reviews:
                    result = classify_review(review)
                    results.append(result)
                    time.sleep(1.0)
                
                df = pd.DataFrame(results)

                # --- Filter UI (only affects table + CSV) ---
                st.subheader("📄 Classified Reviews")

                filter_option = st.selectbox(
                    "🔍 Filter Reviews by Sentiment",
                    options=["All", "Positive", "Negative", "Neutral"],
                    index=0,
                    key="sentiment_filter"
                )

                if filter_option == "All":
                    filtered_df = df.copy()
                else:
                    filtered_df = df[df["sentiment"].str.lower() == filter_option.lower()].copy()

                # Show filtered table
                st.dataframe(filtered_df, use_container_width=True)

                # CSV Download (filtered)
                csv = filtered_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Shown Reviews as CSV",
                    data=csv,
                    file_name="jumia_reviews_filtered.csv",
                    mime="text/csv"
                )

                # --- Sentiment Chart (global, not filtered) ---
                st.subheader("📊 Sentiment Distribution")
                sentiment_counts = df["sentiment"].value_counts()

                if sentiment_counts.empty:
                    st.warning("No sentiment data to visualize.")
                else:
                    fig = px.pie(
                        names=sentiment_counts.index,
                        values=sentiment_counts.values,
                        title="Sentiment Distribution",
                        color_discrete_sequence=px.colors.sequential.RdBu
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # Insight / Analysis
                    top_sentiment = sentiment_counts.idxmax()
                    percentage = sentiment_counts[top_sentiment] / sentiment_counts.sum()
                    st.success(
                        f"🧠 Insight: Most reviews are **{top_sentiment}**, "
                        f"accounting for about **{percentage:.1%}** of the total."
                    )

















# # ---------------- Main Logic ----------------
# if submit:
#     if not url:
#         st.warning("⚠️ Please provide a valid product review page URL.")
#     else:
#         with st.spinner("🔍 Scraping and analyzing..."):
#             reviews = scrape_reviews(url, max_pages)
#             if not reviews:
#                 st.warning("No reviews collected. Check your URL or try fewer pages.")
#             else:
#                 results = []
#                 for review in reviews:
#                     result = classify_review(review)
#                     results.append(result)
#                     time.sleep(1.0)
                
#                 df = pd.DataFrame(results)

#                 # Show table
#                 st.subheader("📄 Classified Reviews")
#                 st.dataframe(df)

#                 # CSV Download
#                 csv = df.to_csv(index=False).encode("utf-8")
#                 st.download_button(
#                     label="📥 Download Reviews as CSV",
#                     data=csv,
#                     file_name="jumia_reviews.csv",
#                     mime="text/csv"
#                 )

#                 # Sentiment Chart
#                 st.subheader("📊 Sentiment Distribution")
#                 sentiment_counts = df["sentiment"].value_counts()

#                 if sentiment_counts.empty:
#                     st.warning("No sentiment data to visualize.")
#                 else:
#                     fig = px.pie(
#                         names=sentiment_counts.index,
#                         values=sentiment_counts.values,
#                         title="Sentiment Distribution",
#                         color_discrete_sequence=px.colors.sequential.RdBu
#                     )
#                     st.plotly_chart(fig, use_container_width=True)

#                     # Insight / Analysis
#                     top_sentiment = sentiment_counts.idxmax()
#                     percentage = sentiment_counts[top_sentiment] / sentiment_counts.sum()
#                     st.success(f"🧠 Insight: Most reviews are **{top_sentiment}**, accounting for about **{percentage:.1%}** of the total.")









# OPENROUTER_API_KEY = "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"



# Jumizer's key from erichardfrancisco@gmail.com account = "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"


# Corinnemckay  Key =  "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"


# import streamlit as st
# import requests
# from bs4 import BeautifulSoup
# from openai import OpenAI
# import pandas as pd
# import json
# import re
# import time
# import plotly.express as px


# # ---------------- Streamlit Config ----------------
# st.set_page_config(
#     page_title="🛍️ Jumia Review Analyzer",
#     layout="centered",
#     page_icon="🛒"
# )

# # ---------------- Sidebar ----------------
# st.sidebar.header("🔧 Configuration")
# url = st.sidebar.text_input("🧾 Review Page URL", placeholder="https://www.jumia.com.ng/catalog/productratingsreviews/sku/...")
# max_pages = st.sidebar.number_input("📄 Max Pages to Scrape", min_value=1, max_value=20, value=3)
# submit = st.sidebar.button("🚀 Analyze Reviews")

# # ---------------- Header ----------------
# col1, col2 = st.columns([1, 4])
# with col1:
#     st.image("https://i.imgur.com/zV6s4zP.png", width=80)
# with col2:
#     st.markdown("<h1 style='color:#FF6600;'>Jumia Sentiment Analyzer</h1>", unsafe_allow_html=True)
#     st.caption("Scrape, Analyze, and Visualize Review Sentiments from Jumia with AI")

# st.markdown("---")

# # ---------------- API Setup ----------------
# api_key = st.secrets["OPENROUTER_API_KEY"]
# client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


# # ---------------- Functions ----------------
# def scrape_reviews(base_url, max_pages=3):
#     """Scrape reviews from Jumia pages"""
#     all_comments = []
#     for page_num in range(1, max_pages + 1):
#         url = f"{base_url}?page={page_num}"
#         try:
#             res = requests.get(url, timeout=10)
#             res.raise_for_status()
#         except Exception as e:
#             st.error(f"Failed to fetch page {page_num}: {e}")
#             break

#         soup = BeautifulSoup(res.content, "html.parser")
#         reviews = soup.find_all("article", class_="-pvs -hr _bet")
#         if not reviews:
#             break

#         for review in reviews:
#             h3 = review.find("h3", class_="-m -fs16 -pvs")
#             p = review.find("p", class_="-pvs")
#             if h3 and p:
#                 comment = f"{h3.text.strip()} {p.text.strip()}"
#                 all_comments.append(comment)

#         time.sleep(1.0)  # avoid getting blocked
#     return all_comments


# def classify_review(comment):
#     """Send review to LLM and parse result safely"""
#     prompt = f"""
#     You are a strict JSON formatter. 
#     Classify the following eCommerce review into:
#     1. Sentiment: Positive, Negative, or Neutral
#     2. Tone: one word only (e.g., happy, angry, disappointed, excited, frustrated)

#     Review: "{comment}"

#     Return JSON ONLY:
#     {{
#       "sentiment": "...",
#       "tone": "...",
#       "comment": "{comment}"
#     }}
#     """

#     try:
#         response = client.chat.completions.create(
#             model="deepseek/deepseek-chat-v3-0324:free",  # free-tier
#             messages=[{"role": "user", "content": prompt}],
#         )
#         reply = response.choices[0].message.content.strip()

#         # Clean and force valid JSON
#         cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", reply, flags=re.IGNORECASE | re.DOTALL)

#         # Attempt JSON parsing
#         try:
#             result = json.loads(cleaned)
#         except:
#             # Fallback wrapper if reply is not pure JSON
#             result = {"sentiment": "Unknown", "tone": "Unknown", "comment": comment}

#         return result

#     except Exception as e:
#         return {"sentiment": "Error", "tone": str(e), "comment": comment}


# # ---------------- Main Logic ----------------
# if submit:
#     if not url:
#         st.warning("⚠️ Please provide a valid product review page URL.")
#     else:
#         with st.spinner("🔍 Scraping and analyzing..."):
#             reviews = scrape_reviews(url, max_pages)
#             if not reviews:
#                 st.warning("No reviews collected. Check your URL or try fewer pages.")
#             else:
#                 results = []
#                 for idx, review in enumerate(reviews, 1):
#                     result = classify_review(review)
#                     results.append(result)
#                     time.sleep(2.0)  # extra delay for free tier safety

#                 df = pd.DataFrame(results)

#                 # Show table
#                 st.subheader("📄 Classified Reviews")
#                 st.dataframe(df)

#                 # CSV Download
#                 csv = df.to_csv(index=False).encode("utf-8")
#                 st.download_button(
#                     label="📥 Download Reviews as CSV",
#                     data=csv,
#                     file_name="jumia_reviews.csv",
#                     mime="text/csv"
#                 )

#                 # Sentiment Chart
#                 st.subheader("📊 Sentiment Distribution")
#                 if "sentiment" in df.columns and not df["sentiment"].isna().all():
#                     sentiment_counts = df["sentiment"].value_counts()
#                     fig = px.pie(
#                         names=sentiment_counts.index,
#                         values=sentiment_counts.values,
#                         title="Sentiment Distribution",
#                         color_discrete_sequence=px.colors.sequential.RdBu
#                     )
#                     st.plotly_chart(fig, use_container_width=True)

#                     # Insight / Analysis
#                     if not sentiment_counts.empty:
#                         top_sentiment = sentiment_counts.idxmax()
#                         percentage = sentiment_counts[top_sentiment] / sentiment_counts.sum()
#                         st.success(f"🧠 Insight: Most reviews are **{top_sentiment}**, accounting for about **{percentage:.1%}** of the total.")
