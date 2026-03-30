import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

#python -m streamlit run app.py
#http://localhost:8501
#Fraud_Detection_Analysis_In_Online_Transaction


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

PAGE_ICON = '💳'
DATA_PATH = 'Bank_Transaction_Fraud_Detection.csv'
ADMIN_USER = 'Furkan123md'
ADMIN_PASS = 'Furkan@github5507'


def local_css():
    st.markdown(
        """
        <style>
            html, body, .stApp {background: linear-gradient(180deg, #eef4fb 0%, #f9fbff 100%) !important;}
            .block-container {padding: 1rem 1rem 1.5rem; max-width: 1200px;}
            .login-card, .hero-card, .info-card, .content-card {background: transparent !important; border-radius: 0; padding: 0; box-shadow: none;}
            .hero-card {background: transparent !important; color: inherit;}
            .hero-card h1 {font-size: 2.4rem; margin-bottom: 0.35rem; color: #0f172a;}
            .hero-card p {font-size: 1rem; line-height: 1.55rem; margin-bottom: 0.75rem; opacity: 0.85; color: #334155;}
            .stButton>button {background-color: #1d4ed8; color: #ffffff; border: none; border-radius: 999px; padding: 0.76rem 1.5rem; font-weight: 600; min-height: 44px;}
            .stButton>button:hover {background-color: #1e40af;}
            .stMetric {border-radius: 20px; background: #f8fafc; padding: 1rem 1rem 0.8rem;}
            .stTextInput>div>div>input, .stNumberInput>div>div>input, .stSelectbox>div>div>div>span {border-radius: 14px; background: #f8fafc; padding: 0.65rem 0.8rem;}
            .stTextInput>div>div>input, .stNumberInput>div>div>input, .stSelectbox>div>div>div>span {border-radius: 16px; background: #f8fafc;}
            .css-k1vhr4 {box-shadow: 0 24px 60px rgba(15,23,42,0.08);} 
            footer {visibility: hidden;}
            header {visibility: hidden;}
            .section-header {font-size: 1.7rem; font-weight: 700; margin-bottom: 0.5rem;}
            .section-description {color: #475569; margin-bottom: 1.5rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )

SELECTED_FEATURES = [
    'Age',
    'Gender',
    'State',
    'City',
    'Account_Type',
    'Bank_Branch',
    'Transaction_Amount',
    'Transaction_Type',
    'Merchant_Category',
    'Account_Balance',
    'Transaction_Device',
    'Device_Type',
    'Transaction_Location',
    'Transaction_Currency',
]
TARGET_COLUMN = 'Is_Fraud'
NUMERIC_COLUMNS = ['Age', 'Transaction_Amount', 'Account_Balance']


def cache_onehot_encoder():
    try:
        return OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown='ignore', sparse=False)


@st.cache_data(show_spinner=False)
def load_data(path):
    df = pd.read_csv(path)
    return df


@st.cache_data(show_spinner=False)
def clean_data(df):
    missing = [col for col in SELECTED_FEATURES + [TARGET_COLUMN] if col not in df.columns]
    if missing:
        raise ValueError(f'Missing expected columns from dataset: {missing}')

    df = df.loc[:, SELECTED_FEATURES + [TARGET_COLUMN]].copy()
    df = df.drop_duplicates()
    df = df.dropna(subset=SELECTED_FEATURES + [TARGET_COLUMN])

    for col in NUMERIC_COLUMNS:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df[col] = df[col].clip(lower, upper)

    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
    df['Amount_to_Balance_Ratio'] = (
        df['Transaction_Amount'] / df['Account_Balance'].replace(0, np.nan)
    ).replace(np.nan, 0)
    return df


@st.cache_resource(show_spinner=False)
def build_pipeline():
    encoder = cache_onehot_encoder()
    categorical_cols = [
        'Gender',
        'State',
        'City',
        'Account_Type',
        'Bank_Branch',
        'Transaction_Type',
        'Merchant_Category',
        'Transaction_Device',
        'Device_Type',
        'Transaction_Location',
        'Transaction_Currency',
    ]
    numeric_cols = ['Age', 'Transaction_Amount', 'Account_Balance', 'Amount_to_Balance_Ratio']

    preprocessor = ColumnTransformer(
        [
            ('cat', encoder, categorical_cols),
            ('num', StandardScaler(), numeric_cols),
        ],
        remainder='drop',
        sparse_threshold=0,
    )

    pipeline = Pipeline(
        [
            ('preprocessor', preprocessor),
            ('smote', SMOTE(random_state=42)),
            ('classifier', LogisticRegression(max_iter=2000, random_state=42)),
        ]
    )
    return pipeline


@st.cache_data(show_spinner=False)
def train_model(df):
    features = SELECTED_FEATURES + ['Amount_to_Balance_Ratio']
    X = df[features]
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1_score': f1_score(y_test, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_test, y_proba),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'classification_report': classification_report(y_test, y_pred),
        'roc_curve': roc_curve(y_test, y_proba),
        'y_test': y_test,
        'y_pred': y_pred,
    }
    return pipeline, metrics


def show_login():
    st.markdown('''
        <div style='text-align:center; margin: 0 auto; max-width: 760px;'>
            <h1 style='font-size:3rem; margin-bottom:0.35rem; color:#0f172a;'>Welcome back</h1>
            <p style='font-size:1.05rem; margin:0; color:#475569;'>Secure bank fraud detection dashboard for modeling, prediction, and analytics.</p>
        </div>
    ''', unsafe_allow_html=True)

    st.write(' ')
    _, col, _ = st.columns([1, 2, 1])
    with col:
        st.markdown('### Secure login')
        username = st.text_input('Username')
        password = st.text_input('Password', type='password')
        if st.button('Login'):
            if username == ADMIN_USER and password == ADMIN_PASS:
                st.session_state.logged_in = True
            else:
                st.error('Invalid username or password.')
        st.markdown('---')
        st.markdown('**Demo credentials**')
        st.write('Username: `Furkan123md`')
        st.write('Password: `Furkan@github5507`')


def show_model_info(df, metrics):
    st.header('Model Info')
    st.subheader('Problem Statement')
    st.write('Detect fraudulent bank transactions using transaction features and customer account data.')

    st.subheader('Why this model works')
    st.write(
        'This model predicts fraud based on customer demographics, transaction details, account state, device and location features.'
    )

    st.markdown('### Features used')
    st.write(SELECTED_FEATURES + ['Amount_to_Balance_Ratio'])

    st.markdown('### Model used')
    st.write('Logistic Regression with SMOTE oversampling and One-Hot Encoding for categorical features.')

    with st.container():
        cols = st.columns(5)
        cols[0].metric('Accuracy', f"{metrics['accuracy']:.4f}")
        cols[1].metric('Precision', f"{metrics['precision']:.4f}")
        cols[2].metric('Recall', f"{metrics['recall']:.4f}")
        cols[3].metric('F1 Score', f"{metrics['f1_score']:.4f}")
        cols[4].metric('ROC-AUC', f"{metrics['roc_auc']:.4f}")

    st.subheader('Classification report')
    st.text(metrics['classification_report'])

    cm = metrics['confusion_matrix']
    fig_cm = px.imshow(
        cm,
        labels=dict(x='Predicted', y='Actual', color='Count'),
        x=['Not Fraud', 'Fraud'],
        y=['Not Fraud', 'Fraud'],
        text_auto=True,
        title='Confusion Matrix',
    )
    st.plotly_chart(fig_cm, use_container_width=True)

    fpr, tpr, _ = metrics['roc_curve']
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name='ROC Curve'))
    fig_roc.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(dash='dash'), showlegend=False)
    )
    fig_roc.update_layout(
        title='ROC Curve', xaxis_title='False Positive Rate', yaxis_title='True Positive Rate'
    )
    st.plotly_chart(fig_roc, use_container_width=True)

    st.subheader('Raw data sample')
    st.dataframe(df.head(10))


def show_prediction(pipeline):
    st.header('Transaction Prediction')
    st.write('Use this form to predict whether a transaction is fraudulent.')

    df = load_data(DATA_PATH)
    cleaned = clean_data(df)
    example = cleaned[SELECTED_FEATURES].head(100)

    left, right = st.columns([2, 1])
    with left:
        form = st.form(key='prediction_form')
        age = form.number_input('Age', min_value=18, max_value=100, value=35)
        gender = form.selectbox('Gender', example['Gender'].unique().tolist())
        state = form.selectbox('State', example['State'].unique().tolist())
        city = form.selectbox('City', example['City'].unique().tolist())
        account_type = form.selectbox('Account Type', example['Account_Type'].unique().tolist())
        bank_branch = form.selectbox('Bank Branch', example['Bank_Branch'].unique().tolist())
        transaction_amount = form.number_input('Transaction Amount', min_value=0.0, value=1000.0)
        transaction_type = form.selectbox('Transaction Type', example['Transaction_Type'].unique().tolist())
        merchant_category = form.selectbox('Merchant Category', example['Merchant_Category'].unique().tolist())
        account_balance = form.number_input('Account Balance', min_value=0.0, value=5000.0)
        transaction_device = form.selectbox('Transaction Device', example['Transaction_Device'].unique().tolist())
        device_type = form.selectbox('Device Type', example['Device_Type'].unique().tolist())
        transaction_location = form.selectbox('Transaction Location', example['Transaction_Location'].unique().tolist())
        transaction_currency = form.selectbox('Transaction Currency', example['Transaction_Currency'].unique().tolist())
        submit = form.form_submit_button('Predict Fraud')

    if submit:
        amount_to_balance_ratio = (
            transaction_amount / account_balance if account_balance != 0 else 0.0
        )
        input_data = {
            'Age': age,
            'Gender': gender,
            'State': state,
            'City': city,
            'Account_Type': account_type,
            'Bank_Branch': bank_branch,
            'Transaction_Amount': transaction_amount,
            'Transaction_Type': transaction_type,
            'Merchant_Category': merchant_category,
            'Account_Balance': account_balance,
            'Transaction_Device': transaction_device,
            'Device_Type': device_type,
            'Transaction_Location': transaction_location,
            'Transaction_Currency': transaction_currency,
            'Amount_to_Balance_Ratio': amount_to_balance_ratio,
        }

        input_df = pd.DataFrame([input_data])
        pred = pipeline.predict(input_df)[0]
        proba = pipeline.predict_proba(input_df)[0, 1]
        label = 'Fraud' if pred == 1 else 'Not Fraud'

        with right:
            st.metric('Prediction result', label)
            st.metric('Fraud probability', f'{proba:.2%}')
            st.success('Prediction complete')
    else:
        with right:
            st.info('Fill in the transaction details and click Predict Fraud to see the result.')


def show_dashboard(df):
    st.header('Dashboard')

    total_transactions = len(df)
    fraud_count = int(df[TARGET_COLUMN].sum())
    fraud_rate = fraud_count / total_transactions if total_transactions else 0

    row1, row2, row3, row4 = st.columns(4)
    row1.metric('Total Transactions', f'{total_transactions:,}')
    row2.metric('Fraud Cases', f'{fraud_count:,}')
    row3.metric('Fraud Rate', f'{fraud_rate:.2%}')
    row4.metric('Unique States', df['State'].nunique())

    st.subheader('Fraud Distribution')
    fraud_counts = df[TARGET_COLUMN].value_counts().reset_index()
    fraud_counts.columns = ['Is_Fraud', 'Count']
    fraud_counts['Is_Fraud'] = fraud_counts['Is_Fraud'].map({0: 'Not Fraud', 1: 'Fraud'})
    fig = px.bar(fraud_counts, x='Is_Fraud', y='Count', color='Is_Fraud', title='Fraud Distribution')
    st.plotly_chart(fig, use_container_width=True)

    st.subheader('Transaction Amount Distribution')
    fig2 = px.histogram(df, x='Transaction_Amount', nbins=40, title='Transaction Amount Distribution')
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader('Fraud by Device Type')
    fraud_device = df.groupby('Device_Type')[TARGET_COLUMN].sum().reset_index().sort_values(TARGET_COLUMN, ascending=False)
    fig3 = px.bar(fraud_device, x='Device_Type', y=TARGET_COLUMN, title='Fraud by Device Type')
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader('Fraud by Transaction Location')
    fraud_location = (
        df.groupby('Transaction_Location')[TARGET_COLUMN]
        .sum()
        .reset_index()
        .sort_values(TARGET_COLUMN, ascending=False)
        .head(20)
    )
    fig4 = px.bar(fraud_location, x='Transaction_Location', y=TARGET_COLUMN, title='Top 20 Fraud by Location')
    st.plotly_chart(fig4, use_container_width=True)

    st.subheader('Fraud by Merchant Category')
    fraud_merchant = (
        df.groupby('Merchant_Category')[TARGET_COLUMN]
        .sum()
        .reset_index()
        .sort_values(TARGET_COLUMN, ascending=False)
        .head(20)
    )
    fig5 = px.bar(fraud_merchant, x='Merchant_Category', y=TARGET_COLUMN, title='Top 20 Fraud by Merchant Category')
    st.plotly_chart(fig5, use_container_width=True)

    st.subheader('Account Balance vs Transaction Amount')
    fig6 = px.scatter(
        df,
        x='Account_Balance',
        y='Transaction_Amount',
        color=TARGET_COLUMN,
        title='Account Balance vs Transaction Amount',
        hover_data=['State', 'City', 'Device_Type'],
    )
    st.plotly_chart(fig6, use_container_width=True)


def main():
    st.set_page_config(page_title='Bank Fraud Detection', page_icon=PAGE_ICON, layout='wide', initial_sidebar_state='expanded')
    local_css()
    if 'logged_in' not in st.session_state:
        st.session_state.logged_in = False

    if not st.session_state.logged_in:
        show_login()
        return

    df = load_data(DATA_PATH)
    cleaned = clean_data(df)
    pipeline, metrics = train_model(cleaned)

    page = st.sidebar.radio('Choose section', ['Model Info', 'Transaction Prediction', 'Dashboard'])
    st.sidebar.markdown('---')
    if st.sidebar.button('Log out'):
        st.session_state.logged_in = False

    if page == 'Model Info':
        show_model_info(cleaned, metrics)
    elif page == 'Transaction Prediction':
        show_prediction(pipeline)
    else:
        show_dashboard(cleaned)


if __name__ == '__main__':
    main()
