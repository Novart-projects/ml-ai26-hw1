from pathlib import Path
import pickle

import altair as alt
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Car price estimator", layout="wide")
model_file = Path(__file__).with_name("car_price.pickle")
if not model_file.exists():
    st.error("Run the training notebook and place car_price.pickle next to app.py.")
    st.stop()

with model_file.open("rb") as file:
    bundle = pickle.load(file)

pipeline = bundle["pipeline"]
defaults = bundle["defaults"]
categories = bundle["categories"]
ranges = bundle["ranges"]
st.title("Used car prices")
st.caption("CarDekho listings · Prices in Indian rupees (INR)")
estimate, market, coefficients = st.tabs(["Price estimate", "Training data", "Model weights"])

with estimate:
    st.subheader("Vehicle details")
    labels = {
        "year": "Model year", "km_driven": "Distance travelled (km)",
        "mileage": "Fuel efficiency (km/l or km/kg)", "engine": "Engine size (cc)",
        "max_power": "Power (bhp)", "fuel": "Fuel", "transmission": "Transmission",
        "owner": "Ownership history", "seats": "Seats", "seller_type": "Seller type",
    }
    car = {}
    left, right = st.columns(2)
    for name in ranges:
        lo, hi = ranges[name]
        car[name] = left.number_input(labels[name], min_value=lo, max_value=hi,
                                      value=defaults[name], step=1 if isinstance(lo, int) else 0.1)
    for name, options in categories.items():
        car[name] = right.selectbox(labels[name], options, index=options.index(defaults[name]))

    row = pd.DataFrame([car], columns=pipeline.feature_names_in_)
    price = pipeline.predict(row)[0]
    if price > 0:
        st.metric("Estimated selling price", f"₹{price:,.0f}")
    else:
        st.warning("The model returned a non-positive price. No reliable estimate is available.")
    st.caption(f"On the test set, {bundle['hit_rate']:.1%} of predictions were within 10% "
               "of the actual selling price. The model does not use make or model name.")

with market:
    st.subheader("Prices in the training sample")
    hist = bundle["histogram"]
    prices = alt.Chart(hist).mark_bar(color="#16776e").encode(
        x=alt.X("low:Q", bin="binned", title="Selling price (INR)", axis=alt.Axis(format="~s")),
        x2="high:Q", y=alt.Y("count:Q", title="Cars"),
        tooltip=[alt.Tooltip("low:Q", title="From (INR)", format=","),
                 alt.Tooltip("high:Q", title="To (INR)", format=","),
                 alt.Tooltip("count:Q", title="Cars")]
    ).properties(height=280)
    st.altair_chart(prices, width="stretch")

    st.subheader("Median price by model year and transmission")
    by_year = bundle["by_year"]
    trend = alt.Chart(by_year).mark_line(point=True).encode(
        x=alt.X("year:O", title="Model year", axis=alt.Axis(labelAngle=-45)),
        y=alt.Y("median_price:Q", title="Median price (INR)", axis=alt.Axis(format="~s")),
        color=alt.Color("transmission:N", title="Transmission", scale=alt.Scale(range=["#187c75", "#ca633a"])),
        tooltip=["year:O", "transmission:N", "count:Q",
                 alt.Tooltip("median_price:Q", title="Median price (INR)", format=",")]
    ).properties(height=280)
    st.altair_chart(trend, width="stretch")
    st.caption("Only groups with at least 10 cars are shown. Group differences may reflect other features.")

with coefficients:
    st.subheader("How the model adjusts the price")
    prep = pipeline.named_steps["preprocess"]
    weights = pd.DataFrame({"feature": prep.get_feature_names_out(),
                            "weight": pipeline.named_steps["model"].coef_})
    chart = alt.Chart(weights).mark_bar().encode(
        y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=300)),
        x=alt.X("weight:Q", title="Coefficient (INR)", axis=alt.Axis(format="~s")),
        color=alt.condition(alt.datum.weight < 0, alt.value("#ca633a"), alt.value("#187c75")),
        tooltip=["feature:N", alt.Tooltip("weight:Q", format=",.1f", title="INR")]
    ).properties(height=26*len(weights))
    st.altair_chart(chart, width="stretch")
    st.caption("Numeric weights are changes for one standard deviation. Category weights are "
               "differences from the reference level, holding the other features fixed.")
    st.write("Reference levels", {labels[k]: values[0] for k, values in categories.items()})
