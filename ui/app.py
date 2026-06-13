import sys
import os

sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from services.predictor import (
    predict_sentiment
)

from database.database_service import (
    DatabaseManager
)

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Twitter Sentiment ML",
    page_icon="🤖",
    layout="wide"
)

# =====================================
# DATABASE
# =====================================

db = DatabaseManager()

# =====================================
# SIDEBAR
# =====================================

st.sidebar.title(
    "🤖 Twitter Sentiment ML"
)

page = st.sidebar.radio(
    "",
    [
        "🏠 Predict Sentiment",
        "📈 Analytics Dashboard",
        "📜 Prediction History"
    ]
)

# =====================================
# PREDICT SENTIMENT PAGE
# =====================================

if page == "🏠 Predict Sentiment":

    st.title(
        "🤖 Twitter Sentiment Analysis using Machine Learning"
    )

    st.write(
        """
        Enter a tweet and let the trained
        Logistic Regression model predict
        its sentiment.
        """
    )

    tweet = st.text_area(
        "Enter Tweet"
    )

    if st.button(
        "Predict Sentiment"
    ):

        if tweet.strip():

            prediction, neg_prob, pos_prob = (
                predict_sentiment(tweet)
            )

            if prediction == 1:

                sentiment = "Positive"
                confidence = pos_prob

                st.success(
                    "😊 Positive Sentiment"
                )

            else:

                sentiment = "Negative"
                confidence = neg_prob

                st.error(
                    "😡 Negative Sentiment"
                )

            st.metric(
                "Confidence Score",
                f"{confidence * 100:.2f}%"
            )

            db.save_prediction(
                tweet,
                sentiment,
                float(confidence)
            )

        else:

            st.warning(
                "Please enter a tweet."
            )

# =====================================
# ANALYTICS DASHBOARD
# =====================================

elif page == "📈 Analytics Dashboard":

    st.title(
        "📈 Analytics Dashboard"
    )

    data = db.get_all_predictions()

    if data:

        df = pd.DataFrame(
            data,
            columns=[
                "ID",
                "Tweet",
                "Sentiment",
                "Confidence"
            ]
        )

        positive = len(
            df[
                df["Sentiment"] == "Positive"
            ]
        )

        negative = len(
            df[
                df["Sentiment"] == "Negative"
            ]
        )

        total = len(df)

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Total Predictions",
                total
            )

        with col2:

            st.metric(
                "Positive",
                positive
            )

        with col3:

            st.metric(
                "Negative",
                negative
            )

        st.divider()

        st.subheader(
            "Sentiment Distribution"
        )

        fig, ax = plt.subplots(
            figsize=(2.8, 2.8)
        )

        ax.pie(
            [positive, negative],
            labels=[
                "Positive",
                "Negative"
            ],
            autopct="%1.1f%%"
        )

        left, center, right = st.columns(
            [2, 1, 2]
        )

        with center:

            st.pyplot(fig)

    else:

        st.info(
            "No predictions available."
        )

# =====================================
# PREDICTION HISTORY
# =====================================

elif page == "📜 Prediction History":

    st.title(
        "📜 Prediction History"
    )

    data = db.get_all_predictions()

    if data:

        df = pd.DataFrame(
            data,
            columns=[
                "ID",
                "Tweet",
                "Sentiment",
                "Confidence"
            ]
        )

        search = st.text_input(
            "🔍 Search Tweets"
        )

        if search:

            df = df[
                df["Tweet"].str.contains(
                    search,
                    case=False,
                    na=False
                )
            ]

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(
                label="📥 Export CSV",
                data=df.to_csv(
                    index=False
                ),
                file_name="prediction_history.csv",
                mime="text/csv"
            )

        with col2:

            if st.button(
                "🗑 Delete History"
            ):

                db.delete_history()

                st.success(
                    "History Deleted"
                )

                st.rerun()

        st.dataframe(
            df,
            use_container_width=True
        )

    else:

        st.info(
            "No prediction history available."
        )