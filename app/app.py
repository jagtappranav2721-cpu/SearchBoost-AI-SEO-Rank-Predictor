import sys
import os

# ---------------------------------------------------
# FIX IMPORT PATH
# ---------------------------------------------------

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)

# ---------------------------------------------------
# IMPORT LIBRARIES
# ---------------------------------------------------

import streamlit as st
import pandas as pd
import joblib

import plotly.express as px
import plotly.graph_objects as go

import shap
import matplotlib.pyplot as plt

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)

from reportlab.lib.styles import (
    getSampleStyleSheet
)

from reportlab.lib.pagesizes import letter

from scraper.feature_extractor import extract_features

from sklearn.metrics import accuracy_score, classification_report

# ---------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------

st.set_page_config(
    page_title="AI SEO Ranking Predictor",
    page_icon="📈",
    layout="wide"
)


# ---------------------------------------------------
# CREATE REPORTS DIRECTORY
# ---------------------------------------------------

os.makedirs(
    "reports",
    exist_ok=True
)


# ---------------------------------------------------
# LOAD TRAINED MODEL
# ---------------------------------------------------

model = joblib.load(
    "model/seo_model.pkl"
)

encoder = joblib.load(
    "model/label_encoder.pkl"
)


# ---------------------------------------------------
# SHAP EXPLAINER
# ---------------------------------------------------

explainer = shap.TreeExplainer(model)


# ---------------------------------------------------
# PDF REPORT FUNCTION
# ---------------------------------------------------

def generate_pdf_report(
    url,
    predicted_label,
    seo_score,
    features,
    recommendations
):

    filename = "reports/seo_report.pdf"

    doc = SimpleDocTemplate(
        filename,
        pagesize=letter
    )

    styles = getSampleStyleSheet()

    elements = []

    # ---------------------------------------------------
    # TITLE
    # ---------------------------------------------------

    elements.append(
        Paragraph(
            "AI SEO Analysis Report",
            styles['Title']
        )
    )

    elements.append(
        Spacer(1, 12)
    )

    # ---------------------------------------------------
    # URL
    # ---------------------------------------------------

    elements.append(
        Paragraph(
            f"<b>Website:</b> {url}",
            styles['BodyText']
        )
    )

    # ---------------------------------------------------
    # SEO RANK
    # ---------------------------------------------------

    elements.append(
        Paragraph(
            f"<b>Predicted SEO Rank:</b> {predicted_label}",
            styles['BodyText']
        )
    )

    # ---------------------------------------------------
    # SEO SCORE
    # ---------------------------------------------------

    elements.append(
        Paragraph(
            f"<b>SEO Health Score:</b> {seo_score}",
            styles['BodyText']
        )
    )

    elements.append(
        Spacer(1, 12)
    )

    # ---------------------------------------------------
    # FEATURES SECTION
    # ---------------------------------------------------

    elements.append(
        Paragraph(
            "SEO Features",
            styles['Heading2']
        )
    )

    for key, value in features.items():

        elements.append(
            Paragraph(
                f"{key}: {value}",
                styles['BodyText']
            )
        )

    elements.append(
        Spacer(1, 12)
    )

    # ---------------------------------------------------
    # RECOMMENDATIONS SECTION
    # ---------------------------------------------------

    elements.append(
        Paragraph(
            "SEO Recommendations",
            styles['Heading2']
        )
    )

    if recommendations:

        for rec in recommendations:

            elements.append(
                Paragraph(
                    f"• {rec}",
                    styles['BodyText']
                )
            )

    else:

        elements.append(
            Paragraph(
                "Website SEO looks well optimized.",
                styles['BodyText']
            )
        )

    # ---------------------------------------------------
    # BUILD PDF
    # ---------------------------------------------------

    doc.build(elements)

    return filename


# ---------------------------------------------------
# APP TITLE
# ---------------------------------------------------

st.title(
    "SearchBoost AI- SEO Rank Predictor"
)

st.write(
    """
    Analyze the websites for SEO Ranking using 
    Machine Learning and Explainable AI
    """
)

st.markdown("---")


# ---------------------------------------------------
# URL INPUT
# ---------------------------------------------------

url = st.text_input(
    "Enter Website URL"
)


# ---------------------------------------------------
# ANALYZE BUTTON
# ---------------------------------------------------

if st.button("Analyze SEO"):

    # ---------------------------------------------------
    # URL VALIDATION
    # ---------------------------------------------------

    if url.strip() == "":

        st.warning(
            "Please enter a valid URL."
        )

    else:

        # ---------------------------------------------------
        # LOADING
        # ---------------------------------------------------

        with st.spinner(
            "Analyzing Website..."
        ):

            # ---------------------------------------------------
            # FEATURE EXTRACTION
            # ---------------------------------------------------

            features = extract_features(url)

        # ---------------------------------------------------
        # CHECK EXTRACTION
        # ---------------------------------------------------

        if features:

            # ---------------------------------------------------
            # REMOVE TEXT COLUMNS
            # ---------------------------------------------------

            features.pop("title", None)

            features.pop(
                "meta_description",
                None
            )

            # ---------------------------------------------------
            # CONVERT TO DATAFRAME
            # ---------------------------------------------------

            input_data = pd.DataFrame(
                [features]
            )

            # ---------------------------------------------------
            # MAKE PREDICTION
            # ---------------------------------------------------

            prediction = model.predict(
                input_data
            )

            predicted_label = (
                encoder.inverse_transform(
                    prediction
                )
            )

            # ---------------------------------------------------
            # DISPLAY PREDICTION
            # ---------------------------------------------------

            st.subheader(
                "Predicted SEO Rank"
            )

            if predicted_label[0] == "High":

                st.success(
                    "HIGH SEO QUALITY"
                )

            elif predicted_label[0] == "Medium":

                st.warning(
                    "MEDIUM SEO QUALITY"
                )

            else:

                st.error(
                    "LOW SEO QUALITY"
                )

            st.markdown("---")

            # ---------------------------------------------------
            # FEATURE DATAFRAME
            # ---------------------------------------------------

            feature_df = pd.DataFrame({

                "Feature": list(
                    features.keys()
                ),

                "Value": list(
                    features.values()
                )
            })

            # ---------------------------------------------------
            # DISPLAY TABLE
            # ---------------------------------------------------

            st.subheader(
                "Extracted SEO Features"
            )

            st.dataframe(
                feature_df,
                use_container_width=True
            )

            # ---------------------------------------------------
            # METRIC CARDS
            # ---------------------------------------------------

            st.subheader(
                "Key SEO Metrics"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Word Count",
                features["word_count"]
            )

            col2.metric(
                "Readability Score",
                round(
                    features["readability_score"],
                    2
                )
            )

            col3.metric(
                "Images",
                features["image_count"]
            )

            st.markdown("---")

            # ---------------------------------------------------
            # BAR CHART
            # ---------------------------------------------------

            st.subheader(
                "SEO Feature Analysis"
            )

            fig = px.bar(
                feature_df,
                x="Feature",
                y="Value",
                title="SEO Features Overview"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # ---------------------------------------------------
            # LINK DISTRIBUTION PIE CHART
            # ---------------------------------------------------

            link_data = pd.DataFrame({

                "Type": [
                    "Internal Links",
                    "External Links"
                ],

                "Count": [
                    features["internal_links"],
                    features["external_links"]
                ]
            })

            pie_chart = px.pie(
                link_data,
                names="Type",
                values="Count",
                title="Link Distribution"
            )

            st.plotly_chart(
                pie_chart,
                use_container_width=True
            )

            st.markdown("---")

            # ---------------------------------------------------
            # SEO HEALTH SCORE
            # ---------------------------------------------------

            st.subheader(
                "SEO Health Score"
            )

            seo_score = 0

            seo_score += min(
                features["word_count"] / 50,
                30
            )

            seo_score += min(
                features["readability_score"] / 2,
                20
            )

            seo_score += min(
                features["internal_links"],
                20
            )

            seo_score += min(
                features["image_count"],
                10
            )

            seo_score += (
                10
                if features["mobile_friendly"]
                else 0
            )

            seo_score += (
                10
                if features["https_status"]
                else 0
            )

            seo_score = min(
                round(seo_score, 2),
                100
            )

            # ---------------------------------------------------
            # GAUGE CHART
            # ---------------------------------------------------

            gauge = go.Figure(

                go.Indicator(

                    mode="gauge+number",

                    value=seo_score,

                    title={
                        "text": "SEO Health Score"
                    },

                    gauge={
                        "axis": {
                            "range": [0, 100]
                        }
                    }
                )
            )

            st.plotly_chart(
                gauge,
                use_container_width=True
            )

            st.markdown("---")

            # ---------------------------------------------------
            # SHAP EXPLAINABLE AI
            # ---------------------------------------------------

            st.subheader(
                "AI Prediction Explanation"
            )

            try:

                shap_values = explainer.shap_values(
                    input_data
                )

                plt.figure(figsize=(5, 5))

                if isinstance(shap_values, list):

                    shap.summary_plot(
                        shap_values[0],
                        input_data,
                        plot_type="bar",
                        show=False
                    )

                else:

                    shap.summary_plot(
                        shap_values,
                        input_data,
                        plot_type="bar",
                        show=False
                    )

                st.pyplot(
                    plt.gcf()
                )

            except Exception as e:

                st.error(
                    f"SHAP visualization error: {e}"
                )

            st.markdown("---")

            # ---------------------------------------------------
            # FEATURE IMPORTANCE
            # ---------------------------------------------------

            st.subheader(
                "Top SEO Influencing Factors"
            )

            importance = pd.DataFrame({

                "Feature": input_data.columns,

                "Importance":
                model.feature_importances_
            })

            importance = importance.sort_values(
                by="Importance",
                ascending=False
            )

            st.dataframe(
                importance,
                use_container_width=True
            )

            st.markdown("---")

            # ---------------------------------------------------
            # SEO SUMMARY
            # ---------------------------------------------------

            st.subheader(
                "SEO Summary"
            )

            if seo_score >= 80:

                st.success(
                    "Excellent SEO Performance"
                )

            elif seo_score >= 50:

                st.warning(
                    "Average SEO Performance"
                )

            else:

                st.error(
                    "Poor SEO Performance"
                )

            st.markdown("---")

            # ---------------------------------------------------
            # AI SEO RECOMMENDATIONS
            # ---------------------------------------------------

            st.subheader(
                "AI SEO Recommendations"
            )

            recommendations = []

            if features["word_count"] < 1000:

                recommendations.append(
                    "Increase website content length."
                )

            if features["readability_score"] < 60:

                recommendations.append(
                    "Improve content readability."
                )

            if features["internal_links"] < 5:

                recommendations.append(
                    "Add more internal links."
                )

            if features["image_count"] < 3:

                recommendations.append(
                    "Add optimized images with alt tags."
                )

            if not features["mobile_friendly"]:

                recommendations.append(
                    "Improve mobile responsiveness."
                )

            if not features["https_status"]:

                recommendations.append(
                    "Enable HTTPS for secure browsing."
                )

            if features["h1_count"] == 0:

                recommendations.append(
                    "Add proper H1 headings."
                )

            # ---------------------------------------------------
            # DISPLAY RECOMMENDATIONS
            # ---------------------------------------------------

            if recommendations:

                for rec in recommendations:

                    st.warning(rec)

            else:

                st.success(
                    "Website SEO looks well optimized."
                )

            st.markdown("---")

            # ---------------------------------------------------
            # PDF REPORT GENERATION
            # ---------------------------------------------------

            pdf_path = generate_pdf_report(
                url,
                predicted_label[0],
                seo_score,
                features,
                recommendations
            )

            # ---------------------------------------------------
            # DOWNLOAD BUTTON
            # ---------------------------------------------------

            with open(pdf_path, "rb") as pdf_file:

                st.download_button(
                    label="📥 Download SEO Report",
                    data=pdf_file,
                    file_name=f"{url}seo_report.pdf",
                    mime="application/pdf"
                )

        else:

            st.error(
                "Feature extraction failed."
            )